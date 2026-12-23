"""Rank Vast.ai's public offers by the whole cost of the first step: hours times price plus about 62 GB of downloads.

One host charged $0.039 per GB and capped its A100s at 100 W, so the download price and the power limit are shown too. No key needed.
"""
import json, urllib.parse, urllib.request

GB = 62
HOURS = {"A100": 1.5, "H100": 0.8, "H200": 0.75, "CMP": 2.4, "6000D": 1.6, "RTX PRO": 1.3}  # guesses
q = {"verified": {"eq": True}, "rentable": {"eq": True}, "num_gpus": {"eq": 1}, "gpu_ram": {"gte": 60000}, "type": "on-demand",
     "order": [["dph_total", "asc"]], "limit": 300, "allocated_storage": 120}
url = "https://console.vast.ai/api/v0/bundles/?q=" + urllib.parse.quote(json.dumps(q))
offers = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python"}), timeout=30))["offers"]
rows = []
for o in offers:
    h = next((v for k, v in HOURS.items() if k in o["gpu_name"]), None)
    if h and o["disk_space"] >= 120:
        rows.append((round(h * o["dph_total"] + GB * o["inet_down_cost"], 2), o["gpu_name"], o["gpu_ram"] // 1024, o["machine_id"], o["id"],
                     round(o["dph_total"], 3), round(GB * o["inet_down_cost"], 2), o["gpu_max_power"], round(o["gpu_mem_bw"]),
                     round(o["dlperf"]), round(100 * o["reliability2"], 1), round(o["inet_down"]), o["geolocation"]))
print("total $ | card | GB | machine | offer | $/h | download $ | max W | memory GB/s | DLPerf | reliability % | Mbps | place")
for r in sorted(rows)[:40]:
    print(*r, sep=" | ")
