"""Step 4 - Mininet topology: 1 OpenFlow switch, 3 legit clients, 1 attacker, 1 server.
Run with: sudo python3 testbed/topo.py   (controller must already listen on 127.0.0.1:6653)
"""
import json, os, time
from pathlib import Path
from mininet.net import Mininet
from mininet.node import RemoteController, OVSKernelSwitch
from mininet.cli import CLI
from mininet.log import setLogLevel


def build():
    net = Mininet(controller=None, switch=OVSKernelSwitch, autoSetMacs=True)
    net.addController("c0", controller=RemoteController, ip="127.0.0.1", port=6653)
    s1 = net.addSwitch("s1", protocols="OpenFlow13")
    server = net.addHost("srv", ip="10.0.0.100/24")
    legit = [net.addHost(f"u{i}", ip=f"10.0.0.{i}/24") for i in (1, 2, 3)]
    atk = net.addHost("atk", ip="10.0.0.66/24")
    for h in [server, atk] + legit:
        net.addLink(h, s1)
    return net, server, legit, atk


RESULTS = Path(__file__).resolve().parent.parent / "results"


def run_demo(net, server, legit, atk, attack_after=15, duration=45):
    RESULTS.mkdir(exist_ok=True)
    # iperf3 serves one client at a time -> one server port per legit user
    for i, u in enumerate(legit):
        server.cmd(f"iperf3 -s -p {5201 + i} -D")
    time.sleep(1)
    for i, u in enumerate(legit):                     # steady legit traffic, 1 JSON report each
        u.cmd(f"iperf3 -c {server.IP()} -p {5201 + i} -t {duration} -b 2M -i 1 -J "
              f"> '{RESULTS}/legit_{u.name}.json' 2>&1 &")   # quoted: path has spaces
    time.sleep(attack_after)
    t_attack = time.time()
    (RESULTS / "attack_start.json").write_text(json.dumps({"t": t_attack}))
    print(f"[demo] SYN flood starts at t={attack_after}s")
    atk.cmd(f"timeout {duration - attack_after} hping3 -S -p 80 --flood --rand-source {server.IP()} > /dev/null 2>&1 &")
    time.sleep(duration - attack_after + 2)
    for f in RESULTS.glob("legit_*.json"):
        os.chmod(f, 0o666)
    os.chmod(RESULTS / "attack_start.json", 0o666)
    server.cmd("pkill iperf3")


if __name__ == "__main__":
    import sys
    setLogLevel("info")
    net, server, legit, atk = build()
    net.start()
    net.pingAll()
    run_demo(net, server, legit, atk)
    if "--no-cli" not in sys.argv:
        CLI(net)
    net.stop()
