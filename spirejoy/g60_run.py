"""Use instance-matched diagnostics in both the driver and spawned workers."""

import sys

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()
    from g60_eval import play

    if __name__ == "__main__":
        for key in sys.argv[2:]:
            play(key, int(sys.argv[1]))
