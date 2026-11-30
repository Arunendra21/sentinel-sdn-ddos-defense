"""Launcher for the controller (os-ken 4.2.2 from PyPI ships no `osken-manager` command).
Run: .venv/bin/python controller/run.py   (listens on OpenFlow port 6653)
"""
import sys
from pathlib import Path

from os_ken.lib import hub
hub.patch(thread=False)                       # same monkey-patching the stock manager does

from os_ken import cfg, log
from os_ken.base.app_manager import AppManager

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    cfg.CONF(args=sys.argv[1:], project="os_ken")
    log.init_log()
    try:
        AppManager.run_apps([str(ROOT / "controller" / "sentinel_controller.py")])
    except AttributeError:        # os-ken's cleanup calls HubThread.kill (missing) on Ctrl+C - harmless
        pass
