"""Gate: reproduce the published routing and insertion values, and the two days 1-5 aggregations (A4.1)."""
import r2
from r2 import *
_, sc, base = load("heldout")
d = V.days15(sc["M1"]["nse"]) - V.days15(sc["M4"]["nse"])
print("routing", boot(d[base], HUC[base]))
nested = np.array([len(visible_up("heldout", i)) > 0 for i in range(G.count)]) & base
d = sc["M0"]["nse"][0] - sc["M1"]["nse"][0]
print("insertion 6 h", nested.sum(), boot(d[nested], HUC[nested]))
