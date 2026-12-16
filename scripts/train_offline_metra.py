"""Launch METRA's trainer with OfflineMETRA in place of METRA.

Same command-line flags as run/train.py, plus --offline_dataset.
"""
import multiprocessing as mp
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _take_flag(argv, name, default=None, cast=None):
    if name not in argv:
        return argv, default
    idx = argv.index(name)
    if idx + 1 >= len(argv):
        raise SystemExit(f'{name} needs a value')
    value = argv[idx + 1]
    if cast is not None:
        value = cast(value)
    return argv[:idx] + argv[idx + 2:], value


def main():
    argv, offline_dataset = _take_flag(sys.argv[1:], '--offline_dataset')
    argv, n_offline_skills = _take_flag(argv, '--n_offline_skills', default=10, cast=int)
    if not offline_dataset:
        raise SystemExit('pass --offline_dataset path/to/transitions.npz')

    sys.argv = [sys.argv[0]] + argv
    import run.train as train_mod
    from iod.offline_metra import OfflineMETRA

    def offline_metra(**kwargs):
        return OfflineMETRA(
            offline_dataset=offline_dataset,
            n_offline_skills=n_offline_skills,
            **kwargs,
        )

    train_mod.METRA = offline_metra
    mp.set_start_method(train_mod.START_METHOD)
    train_mod.run()


if __name__ == '__main__':
    main()
