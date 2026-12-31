"""Post-hoc only. Compare the first opportunity to play now with deferral."""

import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g116_activation as audit
from g118_play import BASE, file, read, settings, stamp

NEW = ("parent", "imitate", "joint")


def binding():
    return patch.multiple(
        audit,
        BASE=BASE,
        CELLS=NEW,
        file=file,
        read=read,
        settings=settings,
        stamp=stamp,
        RESULT=Path("results/graph118-activation.json"),
    )


if __name__ == "__mp_main__":
    binding().start()
elif __name__ == "__main__":
    with binding():
        audit.main(int(sys.argv[1]), NEW)
