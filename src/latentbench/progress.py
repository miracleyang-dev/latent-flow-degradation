"""Keep interactive bars compact and redirected output readable with tail -f."""

import sys

from tqdm import tqdm


class _LogLines:
    def write(self, text):
        if line := text.strip():
            print(line, file=sys.stderr, flush=True)

    def flush(self):
        sys.stderr.flush()


def progress(items, name: str, *, unit="batch", initial=0, total=None):
    interactive = sys.stderr.isatty()
    return tqdm(items, desc=name, unit=unit, initial=initial, total=total,
                file=sys.stderr if interactive else _LogLines(),
                mininterval=1 if interactive else 5, miniters=1,
                dynamic_ncols=interactive, ascii=True,
                bar_format="{desc} {percentage:3.0f}%|{bar:10}| {n_fmt}/{total_fmt} "
                           "[{elapsed} ETA {remaining}, {rate_fmt}{postfix}]")


def stage(message: str):
    print(message, file=sys.stderr, flush=True)
