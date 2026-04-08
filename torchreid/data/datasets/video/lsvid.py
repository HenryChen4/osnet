from __future__ import print_function, absolute_import

import glob
import os.path as osp

import numpy as np


class LSVID(object):
    """
    LS-VID

    Official protocol:
    - train split from `list_sequence/list_seq_train.txt`
    - query split from `test/query.npy`
    - gallery is the full LS-VID test tracklet set
    """

    dataset_dirname = 'LS-VID'

    def __init__(self, root, min_seq_len=0, verbose=True, **kwargs):
        normalized_root = osp.normpath(root)
        if osp.basename(normalized_root) == self.dataset_dirname:
            self.root = normalized_root
        else:
            self.root = osp.join(normalized_root, self.dataset_dirname)

        self.list_seq_train_path = osp.join(self.root, 'list_sequence', 'list_seq_train.txt')
        self.list_seq_test_path = osp.join(self.root, 'list_sequence', 'list_seq_test.txt')
        self.query_idx_path = osp.join(self.root, 'test', 'query.npy')
        self.info_test_path = osp.join(self.root, 'test', 'info_test.npy')

        self._check_before_run()

        test_camids = self._load_test_camids()

        train, num_train_tracklets, num_train_pids, num_train_imgs = self._process_sequence_list(
            self.list_seq_train_path,
            relabel=True,
            min_seq_len=min_seq_len,
        )
        test_tracklets, num_test_tracklets, num_test_pids, num_test_imgs = self._process_sequence_list(
            self.list_seq_test_path,
            relabel=False,
            min_seq_len=min_seq_len,
            camid_lookup=test_camids,
        )

        query_idx = np.load(self.query_idx_path, allow_pickle=True).astype(np.int64).reshape(-1) - 1
        if len(query_idx) == 0:
            raise RuntimeError("No query indices found in '{}'".format(self.query_idx_path))
        if query_idx.min() < 0 or query_idx.max() >= len(test_tracklets):
            raise RuntimeError("Query indices in '{}' are out of range".format(self.query_idx_path))

        query = [test_tracklets[idx] for idx in query_idx.tolist()]
        gallery = test_tracklets

        num_query_tracklets = len(query)
        num_query_pids = len({pid for _, pid, _ in query})
        num_gallery_tracklets = len(gallery)
        num_gallery_pids = num_test_pids

        num_imgs_per_tracklet = num_train_imgs + num_test_imgs
        min_num = np.min(num_imgs_per_tracklet)
        max_num = np.max(num_imgs_per_tracklet)
        avg_num = np.mean(num_imgs_per_tracklet)

        num_total_pids = num_train_pids + num_test_pids
        num_total_tracklets = num_train_tracklets + num_gallery_tracklets

        if verbose:
            print("=> LS-VID loaded")
            print("Dataset statistics:")
            print("  ------------------------------")
            print("  subset   | # ids | # tracklets")
            print("  ------------------------------")
            print("  train    | {:5d} | {:8d}".format(num_train_pids, num_train_tracklets))
            print("  query    | {:5d} | {:8d}".format(num_query_pids, num_query_tracklets))
            print("  gallery  | {:5d} | {:8d}".format(num_gallery_pids, num_gallery_tracklets))
            print("  ------------------------------")
            print("  total    | {:5d} | {:8d}".format(num_total_pids, num_total_tracklets))
            print("  number of images per tracklet: {} ~ {}, average {:.1f}".format(min_num, max_num, avg_num))
            print("  protocol: query subset vs full test gallery")
            print("  ------------------------------")

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids = num_train_pids
        self.num_query_pids = num_query_pids
        self.num_gallery_pids = num_gallery_pids

    def _check_before_run(self):
        required_paths = [
            self.root,
            self.list_seq_train_path,
            self.list_seq_test_path,
            self.query_idx_path,
            self.info_test_path,
        ]
        for required_path in required_paths:
            if not osp.exists(required_path):
                raise RuntimeError("'{}' is not available".format(required_path))

    def _load_test_camids(self):
        info_test = np.load(self.info_test_path, allow_pickle=True)
        if info_test.ndim != 2 or info_test.shape[1] < 4:
            raise RuntimeError("Unexpected LS-VID test info format in '{}'".format(self.info_test_path))
        return info_test[:, 3].astype(np.int64) - 1

    def _read_sequence_lines(self, list_path):
        with open(list_path, 'r') as handle:
            return [line.strip() for line in handle if line.strip()]

    def _resolve_image_paths(self, seq_rel_path):
        seq_dir = osp.join(self.root, osp.dirname(seq_rel_path))
        seq_prefix = osp.basename(seq_rel_path)
        patterns = [
            osp.join(seq_dir, "{}_*.jpg".format(seq_prefix)),
            osp.join(seq_dir, "{}_*.png".format(seq_prefix)),
        ]
        img_paths = []
        for pattern in patterns:
            img_paths.extend(glob.glob(pattern))
        img_paths = sorted(img_paths)
        if not img_paths:
            raise RuntimeError("No frames found for LS-VID tracklet '{}'".format(seq_rel_path))
        return img_paths

    def _infer_camid_from_paths(self, img_paths):
        cam_tokens = {int(osp.basename(img_path).split('_')[2]) for img_path in img_paths}
        if len(cam_tokens) != 1:
            raise RuntimeError("LS-VID tracklet contains multiple camera ids: {}".format(img_paths[0]))
        return cam_tokens.pop() - 1

    def _process_sequence_list(self, list_path, relabel=False, min_seq_len=0, camid_lookup=None):
        lines = self._read_sequence_lines(list_path)
        pid_container = sorted({int(line.rsplit(' ', 1)[1]) for line in lines})
        pid2label = {pid: label for label, pid in enumerate(pid_container)} if relabel else None

        if camid_lookup is not None and len(camid_lookup) != len(lines):
            raise RuntimeError(
                "LS-VID camera metadata count {} does not match sequence list count {}".format(
                    len(camid_lookup), len(lines)
                )
            )

        tracklets = []
        num_imgs_per_tracklet = []
        for idx, line in enumerate(lines):
            seq_rel_path, pid_str = line.rsplit(' ', 1)
            pid = int(pid_str)
            img_paths = self._resolve_image_paths(seq_rel_path)
            if len(img_paths) < min_seq_len:
                continue

            camid = int(camid_lookup[idx]) if camid_lookup is not None else self._infer_camid_from_paths(img_paths)
            if relabel:
                pid = pid2label[pid]

            tracklets.append((tuple(img_paths), pid, camid))
            num_imgs_per_tracklet.append(len(img_paths))

        num_tracklets = len(tracklets)
        num_pids = len(pid_container)
        return tracklets, num_tracklets, num_pids, num_imgs_per_tracklet
