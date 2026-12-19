import numpy as np, pandas as pd, random
from datetime import datetime, timedelta

random.seed(42); np.random.seed(42)
BANKS = ["BankA", "BankB", "BankC", "BankD"]
START = datetime(2026, 11, 1)

# 1. Accounts
accounts = []
for i in range(500):
    accounts.append({"acc": f"ACC{i:04d}", "bank": random.choice(BANKS),
                     "type": "normal", "label": 0})
df_acc = pd.DataFrame(accounts)

# 2. Legit hubs (merchants / payroll): high volume but normal
hubs = df_acc.sample(10, random_state=1).index
df_acc.loc[hubs, "type"] = "hub"

# 3. Mule accounts (ground truth = 1)
mules = df_acc[df_acc.type == "normal"].sample(25, random_state=2).index
df_acc.loc[mules, ["type", "label"]] = ["mule", 1]

txns = []
def add(src, dst, amt, t):
    txns.append({"src": src, "dst": dst, "amount": round(amt, 2), "time": t})

normal = df_acc[df_acc.type == "normal"].acc.tolist()
hub_ids = df_acc[df_acc.type == "hub"].acc.tolist()
mule_ids = df_acc[df_acc.type == "mule"].acc.tolist()

# Normal random transactions
for _ in range(3000):
    s, d = random.sample(normal + mule_ids, 2)
    add(s, d, np.random.lognormal(7, 1), START + timedelta(minutes=random.randint(0, 43200)))

# Legit hubs: many customers -> hub, hub pays out slowly (hours/days later)
for h in hub_ids:
    for _ in range(80):
        t = START + timedelta(minutes=random.randint(0, 43200))
        add(random.choice(normal), h, np.random.lognormal(6, 0.8), t)
        if random.random() < 0.15:
            add(h, random.choice(normal), np.random.lognormal(8, 0.5), t + timedelta(days=random.randint(1, 5)))

# Mule pattern A: fan-in -> rapid pass-through (out within ~30 min)
for m in mule_ids[:15]:
    t0 = START + timedelta(minutes=random.randint(0, 40000))
    total = 0
    for _ in range(random.randint(6, 12)):
        amt = np.random.uniform(2000, 9000); total += amt
        add(random.choice(normal), m, amt, t0 + timedelta(minutes=random.randint(0, 120)))
    add(m, random.choice(mule_ids), total * 0.95, t0 + timedelta(minutes=random.randint(130, 180)))

# Mule pattern B: circular flows (A -> B -> C -> A)
for i in range(15, 24, 3):
    ring = mule_ids[i:i+3]
    t0 = START + timedelta(minutes=random.randint(0, 40000))
    for k in range(3):
        add(ring[k], ring[(k+1) % 3], 15000, t0 + timedelta(minutes=20 * k))

df_tx = pd.DataFrame(txns).sort_values("time").reset_index(drop=True)
df_tx.to_csv("transactions.csv", index=False)
df_acc.to_csv("accounts.csv", index=False)
print(len(df_acc), "accounts,", len(df_tx), "txns,", df_acc.label.sum(), "mules")