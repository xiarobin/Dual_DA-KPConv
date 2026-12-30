import os.path as osp
from collections import deque

from mmengine.fileio import FileClient, get_file_backend
from mmengine.dist import is_main_process
from mmengine.registry import HOOKS
from mmengine.hooks.checkpoint_hook import CheckpointHook


@HOOKS.register_module()
class CheckpointHook_P(CheckpointHook):

    def __init__(self, **kwargs):
        super(CheckpointHook_P, self).__init__(**kwargs)

    def before_train(self, runner) -> None:
        if self.out_dir is None:
            self.out_dir = runner.log_dir

        self.file_client = FileClient.infer_client(self.file_client_args, self.out_dir)

        if self.file_client_args is None:
            self.file_backend = get_file_backend(
                self.out_dir, backend_args=self.backend_args
            )
        else:
            self.file_backend = self.file_client

        if self.out_dir != runner.work_dir:
            basename = osp.basename(runner.work_dir.rstrip(osp.sep))
            self.out_dir = self.file_backend.join_path(
                self.out_dir, basename
            )

        runner.logger.info(f"Checkpoints will be saved to {self.out_dir}.")

        if self.save_best is not None:
            if len(self.key_indicators) == 1:
                if "best_ckpt" not in runner.message_hub.runtime_info:
                    self.best_ckpt_path = None
                else:
                    self.best_ckpt_path = runner.message_hub.get_info("best_ckpt")
            else:
                for key_indicator in self.key_indicators:
                    best_ckpt_name = f"best_ckpt_{key_indicator}"
                    if best_ckpt_name not in runner.message_hub.runtime_info:
                        self.best_ckpt_path_dict[key_indicator] = None
                    else:
                        self.best_ckpt_path_dict[key_indicator] = (
                            runner.message_hub.get_info(best_ckpt_name)
                        )

        if self.max_keep_ckpts > 0:
            keep_ckpt_ids = []
            if "keep_ckpt_ids" in runner.message_hub.runtime_info:
                keep_ckpt_ids = runner.message_hub.get_info("keep_ckpt_ids")

                while len(keep_ckpt_ids) > self.max_keep_ckpts:
                    step = keep_ckpt_ids.pop(0)
                    if is_main_process():
                        path = self.file_backend.join_path(
                            self.out_dir, self.filename_tmpl.format(step)
                        )
                        if self.file_backend.isfile(path):
                            self.file_backend.remove(path)
                        elif self.file_backend.isdir(path):
                            self.file_backend.rmtree(path)

            self.keep_ckpt_ids: deque = deque(keep_ckpt_ids, self.max_keep_ckpts)
