#!/usr/bin/env python3
"""兼容原有命令，安装后也可使用 k12-clean。"""

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from k12_tts.clean import main

    raise SystemExit(main())
