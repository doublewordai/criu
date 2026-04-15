#include "criu-log.h"
#include "plugin.h"
#include "util.h"
#include "cr_options.h"
#include "pid.h"
#include "proc_parse.h"
#include "seize.h"
#include "fault-injection.h"
#include "servicefd.h"

#include <common/list.h>
#include <compel/infect.h>

#include <ctype.h>
#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>
#include <sys/ptrace.h>
#include <sys/stat.h>
#include <sys/wait.h>

#define CUDA_CHECKPOINT "cuda-checkpoint"

#define ACTION_LOCK	  "lock"
#define ACTION_CHECKPOINT "checkpoint"
#define ACTION_RESTORE	  "restore"
#define ACTION_UNLOCK	  "unlock"

#define CUDA_RESTORE_TIDS_FILE "cuda-restore-tids.img"

typedef enum {
	CUDA_TASK_RUNNING = 0,
	CUDA_TASK_LOCKED,
	CUDA_TASK_CHECKPOINTED,
	CUDA_TASK_UNKNOWN = -1
} cuda_task_state_t;

#define CUDA_CKPT_BUF_SIZE (128)

#ifdef LOG_PREFIX
#undef LOG_PREFIX
#endif
#define LOG_PREFIX "cuda_plugin: "

bool plugin_disabled = false;
bool plugin_added_to_inventory = false;

#define MAX_EXT_FILES 64
static struct {
	int id;
	int major;
	int minor;
} ext_file_map[MAX_EXT_FILES];
static int ext_file_count = 0;

struct pid_info {
	int pid;
	char checkpointed;
	cuda_task_state_t initial_task_state;
	struct list_head list;
};

static LIST_HEAD(cuda_pids);

struct restore_pid_info {
	int pid;
	int restore_tid;
	k_rtsigset_t save_sigset;
	struct list_head list;
};
static LIST_HEAD(restore_pids);
static int restore_pid_count = 0;

struct cached_restore_tid {
	int pid;
	int restore_tid;
	struct list_head list;
};
static LIST_HEAD(cached_restore_tids);

static void dealloc_pid_buffer(struct list_head *pid_buf)
{
	struct pid_info *info;
	struct pid_info *n;

	list_for_each_entry_safe(info, n, pid_buf, list) {
		list_del(&info->list);
		xfree(info);
	}
}

static int add_pid_to_buf(struct list_head *pid_buf, int pid, cuda_task_state_t state)
{
	struct pid_info *new = xmalloc(sizeof(*new));
	if (new == NULL)
		return -1;
	new->pid = pid;
	new->checkpointed = 0;
	new->initial_task_state = state;
	list_add_tail(&new->list, pid_buf);
	return 0;
}

static int launch_cuda_checkpoint(const char **args, char *buf, int buf_size)
{
#define READ  0
#define WRITE 1
	int fd[2], buf_off;

	if (pipe(fd) != 0) {
		pr_perror("Couldn't create pipes for reading cuda-checkpoint output");
		return -1;
	}

	buf[0] = '\0';

	int child_pid = fork();
	if (child_pid == -1) {
		pr_perror("Failed to fork to exec cuda-checkpoint");
		close(fd[READ]);
		close(fd[WRITE]);
		return -1;
	}

	if (child_pid == 0) {
		if (dup2(fd[WRITE], STDOUT_FILENO) == -1) {
			pr_perror("unable to clone fd %d->%d", fd[WRITE], STDOUT_FILENO);
			_exit(EXIT_FAILURE);
		}
		if (dup2(fd[WRITE], STDERR_FILENO) == -1) {
			pr_perror("unable to clone fd %d->%d", fd[WRITE], STDERR_FILENO);
			_exit(EXIT_FAILURE);
		}
		close(fd[READ]);
		close_fds(STDERR_FILENO + 1);
		execvp(args[0], (char **)args);
		fprintf(stderr, "execvp(\"%s\") failed: %s\n", args[0], strerror(errno));
		_exit(EXIT_FAILURE);
	}

	close(fd[WRITE]);
	buf_off = 0;
	buf_size--;
	while (buf_off < buf_size) {
		int bytes_read;
		bytes_read = read(fd[READ], buf + buf_off, buf_size - buf_off);
		if (bytes_read == -1) {
			pr_perror("Unable to read output of cuda-checkpoint");
			goto err;
		}
		if (bytes_read == 0)
			break;
		buf_off += bytes_read;
	}
	buf[buf_off] = '\0';

	while (true) {
		char scratch[1024];
		int bytes_read;
		bytes_read = read(fd[READ], scratch, sizeof(scratch));
		if (bytes_read == -1) {
			pr_perror("Unable to read output of cuda-checkpoint");
			goto err;
		}
		if (bytes_read == 0)
			break;
	}
	close(fd[READ]);

	int status, exit_code = -1;
	if (waitpid(child_pid, &status, 0) == -1) {
		pr_perror("Unable to wait for the cuda-checkpoint process %d", child_pid);
		goto err;
	}
	if (WIFSIGNALED(status)) {
		int sig = WTERMSIG(status);
		pr_err("cuda-checkpoint unexpectedly signaled with %d: %s\n", sig, strsignal(sig));
	} else if (WIFEXITED(status)) {
		exit_code = WEXITSTATUS(status);
	} else {
		pr_err("cuda-checkpoint exited improperly: %u\n", status);
	}

	if (exit_code != EXIT_SUCCESS)
		pr_debug("cuda-checkpoint output ===>\n%s\n<=== cuda-checkpoint output\n", buf);

	return exit_code;
err:
	kill(child_pid, SIGKILL);
	waitpid(child_pid, NULL, 0);
	return -1;
}

static int cuda_checkpoint_supports_flag(const char *flag)
{
	char msg_buf[2048];
	const char *args[] = { CUDA_CHECKPOINT, "-h", NULL };
	if (launch_cuda_checkpoint(args, msg_buf, sizeof(msg_buf)) != 0)
		return -1;
	if (strstr(msg_buf, flag) == NULL)
		return 0;
	return 1;
}

static int get_cuda_restore_tid(int root_pid)
{
	char pid_buf[16];
	char pid_out[CUDA_CKPT_BUF_SIZE];
	snprintf(pid_buf, sizeof(pid_buf), "%d", root_pid);
	const char *args[] = { CUDA_CHECKPOINT, "--get-restore-tid", "--pid", pid_buf, NULL };
	int ret = launch_cuda_checkpoint(args, pid_out, sizeof(pid_out));
	if (ret != 0) {
		pr_err("Failed to launch cuda-checkpoint to retrieve restore tid: %s\n", pid_out);
		return -1;
	}
	return atoi(pid_out);
}

static cuda_task_state_t get_task_state_enum(const char *state_str)
{
	if (strncmp(state_str, "running", 7) == 0)
		return CUDA_TASK_RUNNING;
	if (strncmp(state_str, "locked", 6) == 0)
		return CUDA_TASK_LOCKED;
	if (strncmp(state_str, "checkpointed", 12) == 0)
		return CUDA_TASK_CHECKPOINTED;
	pr_err("Unknown CUDA state: %s\n", state_str);
	return CUDA_TASK_UNKNOWN;
}

static cuda_task_state_t get_cuda_state(pid_t pid)
{
	char pid_buf[16];
	char state_str[CUDA_CKPT_BUF_SIZE];
	const char *args[] = { CUDA_CHECKPOINT, "--get-state", "--pid", pid_buf, NULL };
	snprintf(pid_buf, sizeof(pid_buf), "%d", pid);
	if (launch_cuda_checkpoint(args, state_str, sizeof(state_str))) {
		pr_err("Failed to launch cuda-checkpoint to retrieve state: %s\n", state_str);
		return CUDA_TASK_UNKNOWN;
	}
	return get_task_state_enum(state_str);
}

static int cuda_process_checkpoint_action(int pid, const char *action, unsigned int timeout, char *msg_buf, int buf_size)
{
	char pid_buf[16];
	char timeout_buf[16];
	snprintf(pid_buf, sizeof(pid_buf), "%d", pid);
	const char *args[] = { CUDA_CHECKPOINT, "--action", action, "--pid", pid_buf, NULL, NULL, NULL };
	if (timeout > 0) {
		snprintf(timeout_buf, sizeof(timeout_buf), "%d", timeout);
		args[5] = "--timeout";
		args[6] = timeout_buf;
	}
	return launch_cuda_checkpoint(args, msg_buf, buf_size);
}

static int interrupt_restore_thread(int restore_tid, k_rtsigset_t *restore_sigset)
{
	if (ptrace(PTRACE_INTERRUPT, restore_tid, NULL, 0)) {
		pr_perror("Could not interrupt cuda restore tid %d", restore_tid);
		return -1;
	}
	struct proc_status_creds creds;
	if (compel_wait_task(restore_tid, -1, parse_pid_status, NULL, &creds.s, NULL) != COMPEL_TASK_ALIVE) {
		pr_err("compel_wait_task failed after interrupt\n");
		return -1;
	}
	if (ptrace(PTRACE_SETOPTIONS, restore_tid, NULL, PTRACE_O_SUSPEND_SECCOMP | PTRACE_O_TRACESYSGOOD)) {
		pr_perror("Failed to set ptrace options on interrupt for restore tid %d", restore_tid);
		return -1;
	}
	if (ptrace(PTRACE_SETSIGMASK, restore_tid, sizeof(*restore_sigset), restore_sigset)) {
		pr_perror("Unable to restore original sigmask to restore tid %d", restore_tid);
		return -1;
	}
	return 0;
}

static int resume_restore_thread(int restore_tid, k_rtsigset_t *save_sigset)
{
	k_rtsigset_t block;
	if (ptrace(PTRACE_GETSIGMASK, restore_tid, sizeof(*save_sigset), save_sigset)) {
		pr_perror("Failed to get current sigmask for restore tid %d", restore_tid);
		return -1;
	}
	ksigfillset(&block);
	ksigdelset(&block, SIGTRAP);
	if (ptrace(PTRACE_SETSIGMASK, restore_tid, sizeof(block), &block)) {
		pr_perror("Failed to block signals on restore tid %d", restore_tid);
		return -1;
	}
	if (ptrace(PTRACE_SETOPTIONS, restore_tid, NULL, 0)) {
		pr_perror("Could not clear ptrace options on restore tid %d", restore_tid);
		return -1;
	}
	if (ptrace(PTRACE_CONT, restore_tid, NULL, 0)) {
		pr_perror("Could not resume cuda restore tid %d", restore_tid);
		return -1;
	}
	return 0;
}

/* ---- Restore TID cache ---- */

static int get_inner_pid(int host_pid)
{
	char path[64];
	char line[256];
	FILE *f;
	int inner_pid = -1;

	snprintf(path, sizeof(path), "/proc/%d/status", host_pid);
	f = fopen(path, "r");
	if (!f)
		return host_pid;
	while (fgets(line, sizeof(line), f)) {
		if (strncmp(line, "NSpid:", 6) == 0) {
			char *p = line + 6;
			int last = -1;
			while (*p) {
				while (*p == ' ' || *p == '\t') p++;
				if (*p >= '0' && *p <= '9') {
					last = 0;
					while (*p >= '0' && *p <= '9') {
						last = last * 10 + (*p - '0');
						p++;
					}
				} else {
					p++;
				}
			}
			inner_pid = last;
			break;
		}
	}
	fclose(f);
	return inner_pid > 0 ? inner_pid : host_pid;
}

static int get_inner_tid(int host_tid)
{
	char path[64];
	char line[256];
	FILE *f;
	int inner_tid = -1;

	snprintf(path, sizeof(path), "/proc/%d/status", host_tid);
	f = fopen(path, "r");
	if (!f)
		return host_tid;
	while (fgets(line, sizeof(line), f)) {
		if (strncmp(line, "NSpid:", 6) == 0) {
			char *p = line;
			int last = -1;
			while (*p && *p != ':') p++;
			if (*p) p++;
			while (*p) {
				while (*p == ' ' || *p == '\t') p++;
				if (*p >= '0' && *p <= '9') {
					last = 0;
					while (*p >= '0' && *p <= '9') {
						last = last * 10 + (*p - '0');
						p++;
					}
				} else {
					p++;
				}
			}
			inner_tid = last;
			break;
		}
	}
	fclose(f);
	return inner_tid > 0 ? inner_tid : host_tid;
}

static int save_restore_tid_to_cache(int pid, int restore_tid)
{
	struct cached_restore_tid *entry = xmalloc(sizeof(*entry));
	if (!entry)
		return -1;
	entry->pid = pid;
	entry->restore_tid = restore_tid;
	list_add_tail(&entry->list, &cached_restore_tids);
	return 0;
}

static int flush_restore_tid_cache(void)
{
	struct cached_restore_tid *entry;
	int dfd, fd;
	FILE *f;
	if (list_empty(&cached_restore_tids))
		return 0;
	dfd = get_service_fd(IMG_FD_OFF);
	if (dfd < 0) {
		pr_err("no image dir fd for writing restore tid cache\n");
		return -1;
	}
	fd = openat(dfd, CUDA_RESTORE_TIDS_FILE, O_CREAT | O_WRONLY | O_TRUNC, 0644);
	if (fd < 0) {
		pr_perror("Failed to open %s for writing", CUDA_RESTORE_TIDS_FILE);
		return -1;
	}
	f = fdopen(fd, "w");
	if (!f) {
		close(fd);
		return -1;
	}
	list_for_each_entry(entry, &cached_restore_tids, list) {
		fprintf(f, "%d %d\n", entry->pid, entry->restore_tid);
		pr_info("saved restore tid cache: pid=%d restore_tid=%d\n", entry->pid, entry->restore_tid);
	}
	fclose(f);
	return 0;
}

static void free_restore_tid_cache(void)
{
	struct cached_restore_tid *entry, *n;
	list_for_each_entry_safe(entry, n, &cached_restore_tids, list) {
		list_del(&entry->list);
		xfree(entry);
	}
}

static int load_restore_tid_cache(void)
{
	FILE *f;
	int pid, tid, dfd, fd;
	dfd = get_service_fd(IMG_FD_OFF);
	if (dfd < 0) {
		pr_info("no image dir fd for reading restore tid cache (will probe live)\n");
		return 0;
	}
	fd = openat(dfd, CUDA_RESTORE_TIDS_FILE, O_RDONLY);
	if (fd < 0) {
		pr_info("no restore tid cache file (will probe live)\n");
		return 0;
	}
	f = fdopen(fd, "r");
	if (!f) {
		close(fd);
		return 0;
	}
	while (fscanf(f, "%d %d\n", &pid, &tid) == 2) {
		if (save_restore_tid_to_cache(pid, tid)) {
			fclose(f);
			return -1;
		}
		pr_info("loaded restore tid cache: pid=%d restore_tid=%d\n", pid, tid);
	}
	fclose(f);
	return 0;
}

#define CACHE_MISS 0
#define CACHE_NO_GPU -1

static int lookup_cached_restore_tid(int pid)
{
	struct cached_restore_tid *entry;
	list_for_each_entry(entry, &cached_restore_tids, list) {
		if (entry->pid == pid)
			return entry->restore_tid;
	}
	return CACHE_MISS;
}

/* ---- End restore TID cache ---- */

int cuda_plugin_checkpoint_devices(int pid)
{
	int restore_tid;
	char msg_buf[CUDA_CKPT_BUF_SIZE];
	int int_ret;
	int status;
	k_rtsigset_t save_sigset;
	struct pid_info *task_info;
	bool pid_found = false;

	if (plugin_disabled)
		return -ENOTSUP;

	restore_tid = get_cuda_restore_tid(pid);
	if (restore_tid == -1) {
		pr_info("No need to checkpoint devices on pid %d\n", pid);
		return 0;
	}

	{
		int inner_pid = get_inner_pid(pid);
		int inner_tid = get_inner_tid(restore_tid);
		pr_info("caching restore tid: host_pid=%d inner_pid=%d host_tid=%d inner_tid=%d\n",
			pid, inner_pid, restore_tid, inner_tid);
		save_restore_tid_to_cache(inner_pid, inner_tid);
	}

	list_for_each_entry(task_info, &cuda_pids, list) {
		if (task_info->pid == pid) {
			if (task_info->initial_task_state == CUDA_TASK_CHECKPOINTED) {
				pr_info("pid %d already in a checkpointed state\n", pid);
				return 0;
			}
			pid_found = true;
			break;
		}
	}

	if (pid_found == false) {
		pr_err("Failed to track pid %d\n", pid);
		return -1;
	}

	pr_info("Checkpointing CUDA devices on pid %d restore_tid %d\n", pid, restore_tid);
	if (resume_restore_thread(restore_tid, &save_sigset))
		return -1;

	task_info->checkpointed = 1;
	status = cuda_process_checkpoint_action(pid, ACTION_CHECKPOINT, 0, msg_buf, sizeof(msg_buf));
	if (status)
		pr_err("CHECKPOINT_DEVICES failed with %s\n", msg_buf);

	int_ret = interrupt_restore_thread(restore_tid, &save_sigset);
	return status != 0 ? -1 : int_ret;
}
CR_PLUGIN_REGISTER_HOOK(CR_PLUGIN_HOOK__CHECKPOINT_DEVICES, cuda_plugin_checkpoint_devices);

int cuda_plugin_pause_devices(int pid)
{
	int restore_tid;
	char msg_buf[CUDA_CKPT_BUF_SIZE];
	cuda_task_state_t task_state;

	if (plugin_disabled)
		return -ENOTSUP;

	restore_tid = get_cuda_restore_tid(pid);
	if (restore_tid == -1) {
		int inner_pid = get_inner_pid(pid);
		save_restore_tid_to_cache(inner_pid, -1);
		pr_info("no need to pause devices on pid %d (inner_pid=%d, cached as no-gpu)\n", pid, inner_pid);
		return 0;
	}

	task_state = get_cuda_state(restore_tid);
	if (task_state == CUDA_TASK_UNKNOWN) {
		pr_err("Failed to get CUDA state for PID %d\n", restore_tid);
		return -1;
	}

	if (!plugin_added_to_inventory) {
		if (add_inventory_plugin(CR_PLUGIN_DESC.name)) {
			pr_err("Failed to add CUDA plugin to inventory image\n");
			return -1;
		}
		plugin_added_to_inventory = true;
	}

	if (task_state == CUDA_TASK_LOCKED) {
		pr_info("pid %d already in a locked state\n", pid);
		add_pid_to_buf(&cuda_pids, pid, CUDA_TASK_LOCKED);
		return 0;
	}

	if (task_state == CUDA_TASK_CHECKPOINTED) {
		add_pid_to_buf(&cuda_pids, pid, CUDA_TASK_CHECKPOINTED);
		return 0;
	}

	pr_info("pausing devices on pid %d\n", pid);
	int status = cuda_process_checkpoint_action(pid, ACTION_LOCK, opts.timeout * 1000, msg_buf, sizeof(msg_buf));
	if (status) {
		pr_err("PAUSE_DEVICES failed with %s\n", msg_buf);
		if (alarm_timeouted())
			goto unlock;
		return -1;
	}

	if (add_pid_to_buf(&cuda_pids, pid, CUDA_TASK_RUNNING)) {
		pr_err("unable to track paused pid %d\n", pid);
		goto unlock;
	}

	return 0;
unlock:
	status = cuda_process_checkpoint_action(pid, ACTION_UNLOCK, 0, msg_buf, sizeof(msg_buf));
	if (status)
		pr_err("Failed to unlock process status %s, pid %d may hang\n", msg_buf, pid);
	return -1;
}
CR_PLUGIN_REGISTER_HOOK(CR_PLUGIN_HOOK__PAUSE_DEVICES, cuda_plugin_pause_devices)

int resume_device(int pid, int checkpointed, cuda_task_state_t initial_task_state)
{
	char msg_buf[CUDA_CKPT_BUF_SIZE];
	int status;
	int ret = 0;
	int int_ret;
	k_rtsigset_t save_sigset;

	if (initial_task_state == CUDA_TASK_UNKNOWN) {
		pr_info("skip resume for PID %d (unknown state)\n", pid);
		return 0;
	}

	int restore_tid = get_cuda_restore_tid(pid);
	if (restore_tid == -1) {
		pr_info("No need to resume devices on pid %d\n", pid);
		return 0;
	}

	pr_info("resuming devices on pid %d\n", pid);
	pr_debug("Restore thread pid %d found for real pid %d\n", restore_tid, pid);
	if (resume_restore_thread(restore_tid, &save_sigset))
		return -1;

	if (checkpointed && (initial_task_state == CUDA_TASK_RUNNING || initial_task_state == CUDA_TASK_LOCKED)) {
		status = cuda_process_checkpoint_action(pid, ACTION_RESTORE, 0, msg_buf, sizeof(msg_buf));
		if (status) {
			pr_err("RESUME_DEVICES RESTORE failed with %s\n", msg_buf);
			ret = -1;
			goto interrupt;
		}
	}

	if (initial_task_state == CUDA_TASK_RUNNING) {
		status = cuda_process_checkpoint_action(pid, ACTION_UNLOCK, 0, msg_buf, sizeof(msg_buf));
		if (status) {
			pr_err("RESUME_DEVICES UNLOCK failed with %s\n", msg_buf);
			ret = -1;
		}
	}

interrupt:
	int_ret = interrupt_restore_thread(restore_tid, &save_sigset);
	return ret != 0 ? ret : int_ret;
}

static int launch_cuda_checkpoint_async(const char **args)
{
	int child_pid = fork();
	if (child_pid == -1) {
		pr_perror("Failed to fork for async cuda-checkpoint");
		return -1;
	}
	if (child_pid == 0) {
		close_fds(STDERR_FILENO + 1);
		execvp(args[0], (char **)args);
		_exit(EXIT_FAILURE);
	}
	return child_pid;
}

int cuda_plugin_resume_devices_late(int pid)
{
	struct restore_pid_info *rpi;

	if (plugin_disabled)
		return -ENOTSUP;

	rpi = xmalloc(sizeof(*rpi));
	if (rpi == NULL)
		return -1;

	rpi->pid = pid;
	rpi->restore_tid = -1;
	list_add_tail(&rpi->list, &restore_pids);
	restore_pid_count++;

	pr_info("collected pid %d for parallel restore (%d so far)\n", pid, restore_pid_count);
	return 0;
}
CR_PLUGIN_REGISTER_HOOK(CR_PLUGIN_HOOK__RESUME_DEVICES_LATE, cuda_plugin_resume_devices_late)

int cuda_plugin_resume_devices_late_flush(void)
{
	struct restore_pid_info *rpi;
	int ret = 0;
	int i;

	if (plugin_disabled)
		return -ENOTSUP;

	if (restore_pid_count == 0)
		return 0;

	pr_info("parallel restore: %d candidate processes\n", restore_pid_count);

	/* Phase 0: Resolve restore TIDs — use cache when available */
	{
		struct restore_pid_info *n;
		int cached_hits = 0;
		int probed = 0;
		int uncached = 0;

		list_for_each_entry_safe(rpi, n, &restore_pids, list) {
			int inner_pid = get_inner_pid(rpi->pid);
			int inner_tid = lookup_cached_restore_tid(inner_pid);
			if (inner_tid == CACHE_NO_GPU) {
				pr_info("pid %d has no GPU state (cached, inner_pid=%d)\n", rpi->pid, inner_pid);
				list_del(&rpi->list);
				xfree(rpi);
				restore_pid_count--;
				cached_hits++;
				continue;
			}
			if (inner_tid > 0) {
				/* Find the host TID that maps to this inner TID */
				char task_dir[64];
				DIR *d;
				struct dirent *de;
				int host_tid = -1;
				snprintf(task_dir, sizeof(task_dir), "/proc/%d/task", rpi->pid);
				d = opendir(task_dir);
				if (d) {
					while ((de = readdir(d)) != NULL) {
						int t;
						if (de->d_name[0] == '.')
							continue;
						t = atoi(de->d_name);
						if (t > 0 && get_inner_tid(t) == inner_tid) {
							host_tid = t;
							break;
						}
					}
					closedir(d);
				}
				if (host_tid > 0) {
					rpi->restore_tid = host_tid;
					cached_hits++;
					pr_info("pid %d restore_tid=%d (cached: inner_pid=%d inner_tid=%d)\n",
						rpi->pid, host_tid, inner_pid, inner_tid);
				}
			}
		}

		list_for_each_entry(rpi, &restore_pids, list) {
			if (rpi->restore_tid == -1)
				uncached++;
		}

		if (uncached > 0) {
			int *tid_children = xmalloc(uncached * sizeof(int));
			int *tid_pipes = xmalloc(uncached * sizeof(int));
			struct restore_pid_info **rpi_arr = xmalloc(uncached * sizeof(void *));
			int idx = 0;

			if (!tid_children || !tid_pipes || !rpi_arr) {
				xfree(tid_children);
				xfree(tid_pipes);
				xfree(rpi_arr);
				ret = -1;
				goto cleanup;
			}

			list_for_each_entry(rpi, &restore_pids, list) {
				int pfd[2];
				if (rpi->restore_tid != -1)
					continue;
				rpi_arr[idx] = rpi;
				if (pipe(pfd) != 0) {
					tid_children[idx] = -1;
					tid_pipes[idx] = -1;
					idx++;
					continue;
				}
				tid_children[idx] = fork();
				if (tid_children[idx] == -1) {
					close(pfd[0]); close(pfd[1]);
					tid_pipes[idx] = -1;
					idx++;
					continue;
				}
				if (tid_children[idx] == 0) {
					char pb[16];
					close(pfd[0]);
					dup2(pfd[1], STDOUT_FILENO);
					dup2(pfd[1], STDERR_FILENO);
					close(pfd[1]);
					close_fds(STDERR_FILENO + 1);
					snprintf(pb, sizeof(pb), "%d", rpi->pid);
					{
						const char *a[] = { CUDA_CHECKPOINT, "--get-restore-tid", "--pid", pb, NULL };
						execvp(a[0], (char **)a);
					}
					_exit(EXIT_FAILURE);
				}
				close(pfd[1]);
				tid_pipes[idx] = pfd[0];
				idx++;
			}

			for (i = 0; i < uncached; i++) {
				char buf[CUDA_CKPT_BUF_SIZE];
				int off = 0;
				int wstatus;
				if (tid_children[i] == -1 || tid_pipes[i] == -1) {
					list_del(&rpi_arr[i]->list);
					xfree(rpi_arr[i]);
					restore_pid_count--;
					continue;
				}
				while (off < (int)sizeof(buf) - 1) {
					int r = read(tid_pipes[i], buf + off, sizeof(buf) - 1 - off);
					if (r <= 0) break;
					off += r;
				}
				buf[off] = '\0';
				close(tid_pipes[i]);
				waitpid(tid_children[i], &wstatus, 0);
				if (!WIFEXITED(wstatus) || WEXITSTATUS(wstatus) != 0) {
					pr_info("pid %d has no GPU state, skipping (probed)\n", rpi_arr[i]->pid);
					list_del(&rpi_arr[i]->list);
					xfree(rpi_arr[i]);
					restore_pid_count--;
				} else {
					rpi_arr[i]->restore_tid = atoi(buf);
					probed++;
					pr_info("pid %d restore_tid=%d (probed)\n", rpi_arr[i]->pid, rpi_arr[i]->restore_tid);
				}
			}
			xfree(tid_children);
			xfree(tid_pipes);
			xfree(rpi_arr);
		}

		list_for_each_entry_safe(rpi, n, &restore_pids, list) {
			if (rpi->restore_tid <= 0) {
				pr_info("pid %d: no valid restore_tid, removing\n", rpi->pid);
				list_del(&rpi->list);
				xfree(rpi);
				restore_pid_count--;
			}
		}

		pr_info("TID resolution: %d cached, %d probed, %d total GPU processes\n",
			cached_hits, probed, restore_pid_count);
	}

	if (restore_pid_count == 0) {
		pr_info("no GPU processes found\n");
		goto cleanup;
	}

	pr_info("parallel restore: %d GPU processes after TID resolution\n", restore_pid_count);

	/* Phase 1: Resume all restore threads */
	list_for_each_entry(rpi, &restore_pids, list) {
		pr_info("resuming restore thread %d for pid %d\n", rpi->restore_tid, rpi->pid);
		if (resume_restore_thread(rpi->restore_tid, &rpi->save_sigset)) {
			pr_err("Failed to resume restore thread for pid %d\n", rpi->pid);
			ret = -1;
			goto cleanup;
		}
	}

	/* Phase 2: Fork all cuda-checkpoint --action restore in parallel */
	{
		int *children = xmalloc(restore_pid_count * sizeof(int));
		if (!children) { ret = -1; goto cleanup; }

		i = 0;
		list_for_each_entry(rpi, &restore_pids, list) {
			char pid_buf[16];
			snprintf(pid_buf, sizeof(pid_buf), "%d", rpi->pid);
			{
				const char *args[] = { CUDA_CHECKPOINT, "--action", ACTION_RESTORE, "--pid", pid_buf, NULL };
				pr_info("launching parallel restore for pid %d\n", rpi->pid);
				children[i] = launch_cuda_checkpoint_async(args);
			}
			if (children[i] == -1) {
				pr_err("Failed to fork restore for pid %d\n", rpi->pid);
				ret = -1;
			}
			i++;
		}

		for (i = 0; i < restore_pid_count; i++) {
			int wstatus;
			if (children[i] == -1)
				continue;
			if (waitpid(children[i], &wstatus, 0) == -1) {
				pr_perror("waitpid failed for restore child %d", children[i]);
				ret = -1;
			} else if (!WIFEXITED(wstatus) || WEXITSTATUS(wstatus) != 0) {
				pr_err("cuda-checkpoint restore failed for child %d (status %d)\n", children[i], wstatus);
				ret = -1;
			}
		}

		if (ret) {
			xfree(children);
			goto cleanup;
		}

		/* Phase 3: Fork all cuda-checkpoint --action unlock in parallel */
		i = 0;
		list_for_each_entry(rpi, &restore_pids, list) {
			char pid_buf[16];
			snprintf(pid_buf, sizeof(pid_buf), "%d", rpi->pid);
			{
				const char *args[] = { CUDA_CHECKPOINT, "--action", ACTION_UNLOCK, "--pid", pid_buf, NULL };
				pr_info("launching parallel unlock for pid %d\n", rpi->pid);
				children[i] = launch_cuda_checkpoint_async(args);
			}
			if (children[i] == -1) {
				pr_err("Failed to fork unlock for pid %d\n", rpi->pid);
				ret = -1;
			}
			i++;
		}

		for (i = 0; i < restore_pid_count; i++) {
			int wstatus;
			if (children[i] == -1)
				continue;
			if (waitpid(children[i], &wstatus, 0) == -1) {
				pr_perror("waitpid failed for unlock child %d", children[i]);
				ret = -1;
			} else if (!WIFEXITED(wstatus) || WEXITSTATUS(wstatus) != 0) {
				pr_err("cuda-checkpoint unlock failed for child %d (status %d)\n", children[i], wstatus);
				ret = -1;
			}
		}

		xfree(children);
	}

cleanup:
	list_for_each_entry(rpi, &restore_pids, list) {
		pr_info("interrupting restore thread %d for pid %d\n", rpi->restore_tid, rpi->pid);
		if (interrupt_restore_thread(rpi->restore_tid, &rpi->save_sigset)) {
			pr_err("Failed to interrupt restore thread for pid %d\n", rpi->pid);
			ret = -1;
		}
	}

	{
		struct restore_pid_info *n;
		list_for_each_entry_safe(rpi, n, &restore_pids, list) {
			list_del(&rpi->list);
			xfree(rpi);
		}
	}
	restore_pid_count = 0;
	return ret;
}
CR_PLUGIN_REGISTER_HOOK(CR_PLUGIN_HOOK__RESUME_DEVICES_LATE_FLUSH, cuda_plugin_resume_devices_late_flush)

static bool is_cuda_device_available(void)
{
	const char *gpu_path = "/proc/driver/nvidia/gpus/";
	struct stat sb;
	if (stat(gpu_path, &sb) != 0)
		return false;
	return S_ISDIR(sb.st_mode);
}

int cuda_plugin_init(int stage)
{
	int ret;

	if (stage == CR_PLUGIN_STAGE__PRE_DUMP) {
		plugin_disabled = true;
		return 0;
	}

	if (stage == CR_PLUGIN_STAGE__RESTORE) {
		if (!check_and_remove_inventory_plugin(CR_PLUGIN_DESC.name, strlen(CR_PLUGIN_DESC.name))) {
			plugin_disabled = true;
			return 0;
		}
		if (load_restore_tid_cache())
			pr_warn("Failed to load restore tid cache, will probe live\n");
	}

	if (!fault_injected(FI_PLUGIN_CUDA_FORCE_ENABLE) && !is_cuda_device_available()) {
		pr_info("No GPU device found; CUDA plugin is disabled\n");
		plugin_disabled = true;
		return 0;
	}

	ret = cuda_checkpoint_supports_flag("--action");
	if (ret == -1) {
		pr_warn("check that %s is present in $PATH\n", CUDA_CHECKPOINT);
		plugin_disabled = true;
		return 0;
	}

	if (ret == 0) {
		pr_warn("cuda-checkpoint --action flag not supported, an r555 or higher version driver is required. Disabling CUDA plugin\n");
		plugin_disabled = true;
		return 0;
	}

	pr_info("initialized: %s stage %d\n", CR_PLUGIN_DESC.name, stage);

	if (stage == CR_PLUGIN_STAGE__DUMP)
		INIT_LIST_HEAD(&cuda_pids);

	set_compel_interrupt_only_mode();
	return 0;
}

void cuda_plugin_fini(int stage, int ret)
{
	if (plugin_disabled)
		return;

	if (stage == CR_PLUGIN_STAGE__DUMP && ret == 0)
		flush_restore_tid_cache();
	free_restore_tid_cache();

	pr_info("finished %s stage %d err %d\n", CR_PLUGIN_DESC.name, stage, ret);

	if (stage == CR_PLUGIN_STAGE__DUMP && (opts.final_state == TASK_ALIVE || ret != 0)) {
		struct pid_info *info;
		list_for_each_entry(info, &cuda_pids, list) {
			resume_device(info->pid, info->checkpointed, info->initial_task_state);
		}
	}
	if (stage == CR_PLUGIN_STAGE__DUMP)
		dealloc_pid_buffer(&cuda_pids);
}
/*
 * Claim NVIDIA control and UVM device FDs so CRIU saves them as ext-files
 * rather than failing with "Can't dump file of that type".  The actual
 * device state is handled by cuda-checkpoint via PAUSE/CHECKPOINT/RESUME
 * hooks; we just need to stop the FD dump from rejecting these chr devs.
 */
#define NVIDIA_MAJOR 195
#define NVIDIA_UVM_MAJOR 510

int cuda_plugin_dump_ext_file(int fd, int id)
{
	struct stat st;

	if (fstat(fd, &st) == -1)
		return -ENOTSUP;

	if (!S_ISCHR(st.st_mode))
		return -ENOTSUP;

	if (major(st.st_rdev) == NVIDIA_MAJOR ||
	    major(st.st_rdev) == NVIDIA_UVM_MAJOR) {
		if (ext_file_count < MAX_EXT_FILES) {
			ext_file_map[ext_file_count].id = id;
			ext_file_map[ext_file_count].major = major(st.st_rdev);
			ext_file_map[ext_file_count].minor = minor(st.st_rdev);
			ext_file_count++;
		}
		pr_info("cuda_plugin: claiming nvidia ext file fd %d (dev %d:%d) id %#x\n",
			fd, major(st.st_rdev), minor(st.st_rdev), id);
		return 0;
	}

	return -ENOTSUP;
}
CR_PLUGIN_REGISTER_HOOK(CR_PLUGIN_HOOK__DUMP_EXT_FILE, cuda_plugin_dump_ext_file)

/*
 * On restore, we don't know which ext-file IDs are ours (the dump-side map
 * isn't persisted). Open /dev/nvidiactl for every ext-file restore request;
 * the kernel will hand back a valid FD. If another plugin claims the ID
 * first (returning a non-negative FD), CRIU won't call us.
 *
 * This works because nvidiactl is the control device — opening it is
 * idempotent and doesn't create GPU-specific state. The actual CUDA
 * context is restored separately by cuda-checkpoint --action restore.
 */
int cuda_plugin_restore_ext_file(int id)
{
	int fd;

	if (plugin_disabled)
		return -ENOTSUP;

	fd = open("/dev/nvidiactl", O_RDWR);
	if (fd < 0) {
		pr_perror("cuda_plugin: failed to open /dev/nvidiactl for ext file id %#x", id);
		return -ENOTSUP;
	}

	pr_info("cuda_plugin: restored ext file id %#x -> /dev/nvidiactl (fd %d)\n", id, fd);
	return fd;
}
CR_PLUGIN_REGISTER_HOOK(CR_PLUGIN_HOOK__RESTORE_EXT_FILE, cuda_plugin_restore_ext_file)

CR_PLUGIN_REGISTER("cuda_plugin", cuda_plugin_init, cuda_plugin_fini)
