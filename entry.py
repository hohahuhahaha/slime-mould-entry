"""Beat-the-slime-mould entry.

One deterministic recipe for every city:
1. Nodes = the 50 peaks plus extra population centres (greedy by smoothed
   population, spaced apart).
2. Start from the Euclidean minimum spanning tree over the peaks.
3. Greedily add the candidate edge (nearby node pairs) with the best
   combined gain per km: newly covered population (within 1 km of track),
   peak-to-peak detour reduction, and bridge kilometres removed.
   Stop when the best gain no longer pays for its track.
No stored networks, no place lists, no internet, fixed parameters.
"""
import json, math, os, sys
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra as sp_dijkstra, minimum_spanning_tree
from scipy.spatial.distance import cdist

P = dict(extra=280, spacing=0.95, knn=8, max_edge=8.0,
         w_cov=900.0, w_det=120.0, w_cut=3500.0, alpha=1.0, max_len=720.0)
for k in list(P):
    if os.environ.get("SLIME_" + k.upper()):
        P[k] = type(P[k])(os.environ["SLIME_" + k.upper()])


def build(city):
    peaks = [list(p) for p in city["peaks"]]; npeaks = len(peaks)
    X = np.array(city["people"], float); total = X[:, 2].sum()
    tree = cKDTree(X[:, :2])
    smooth = np.array([X[idx, 2].sum() for idx in tree.query_ball_point(X[:, :2], 1.5)])
    nodes = [np.array(p, float) for p in peaks]
    pf0 = float(np.clip((total / 4e6) ** 0.85, 0.65, 3.2))
    extra_n = int(P["extra"] * np.clip(pf0, 0.85, 1.55))
    spacing = P["spacing"] / float(np.clip(pf0, 0.9, 1.35))
    for i in np.argsort(-smooth, kind="stable"):
        if len(nodes) >= npeaks + extra_n:
            break
        p = X[i, :2]
        if min(np.hypot(*(np.array(nodes) - p).T)) >= spacing:
            nodes.append(p.copy())
    T = np.array(nodes); n = len(T)
    pop_factor = float(np.clip((total / 4e6) ** 0.85, 0.65, 3.2))
    # candidate edges
    cand = set()
    try:
        for t in Delaunay(T).simplices:
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                cand.add((min(int(a), int(b)), max(int(a), int(b))))
    except Exception:
        pass
    _, idx = cKDTree(T).query(T, k=min(P["knn"] + 1, n))
    for a in range(n):
        for b in idx[a][1:]:
            cand.add((min(a, int(b)), max(a, int(b))))
    cand = sorted(e for e in cand if 0.05 < math.dist(T[e[0]], T[e[1]]) <= P["max_edge"])
    elen = np.array([math.dist(T[a], T[b]) for a, b in cand])
    # coverage matrix: candidate edge -> people cells within 1 km
    cover = np.zeros((len(cand), len(X)), dtype=bool)
    for ei, (a, b) in enumerate(cand):
        p, q = T[a], T[b]; m = max(2, int(math.dist(p, q) / 0.25) + 1)
        samples = p + (q - p) * np.linspace(0, 1, m)[:, None]
        seen = set()
        for ids in tree.query_ball_point(samples, 1.0):
            seen.update(ids)
        if seen:
            cover[ei, list(seen)] = True
    emap = {e: i for i, e in enumerate(cand)}
    # start: MST over peaks (direct edges, may not be in cand: add them)
    M = minimum_spanning_tree(cdist(T[:npeaks], T[:npeaks])).tocoo()
    chosen = []
    for a, b in zip(M.row, M.col):
        e = (min(int(a), int(b)), max(int(a), int(b))); chosen.append(e)
        if e not in emap:
            emap[e] = len(cand); cand.append(e)
            elen = np.append(elen, math.dist(T[e[0]], T[e[1]]))
            row = np.zeros((1, len(X)), dtype=bool)
            p, q = T[e[0]], T[e[1]]; m = max(2, int(math.dist(p, q) / 0.25) + 1)
            samples = p + (q - p) * np.linspace(0, 1, m)[:, None]
            seen = set()
            for ids in tree.query_ball_point(samples, 1.0):
                seen.update(ids)
            if seen:
                row[0, list(seen)] = True
            cover = np.vstack([cover, row])
    chosen_set = set(chosen)
    connected = set(range(npeaks))
    covered = np.zeros(len(X), dtype=bool)
    for e in chosen:
        covered |= cover[emap[e]]
    length = float(sum(math.dist(T[a], T[b]) for a, b in chosen))
    straight = cdist(T[:npeaks], T[:npeaks])
    iu = np.triu_indices(npeaks, 1)

    def peak_dists():
        rows, cols, vals = [], [], []
        for a, b in chosen:
            d = math.dist(T[a], T[b]); rows += [a, b]; cols += [b, a]; vals += [d, d]
        G = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        return sp_dijkstra(G, indices=list(range(npeaks)))  # peaks x all nodes

    def bridge_km_on_paths():
        """Bridge tree parent structure for gain estimation."""
        adj = [[] for _ in range(n)]
        for a, b in chosen:
            adj[a].append(b); adj[b].append(a)
        tin = {}; low = {}; timer = [0]; bridges = []
        sys.setrecursionlimit(100000)
        def dfs(u, p):
            tin[u] = low[u] = timer[0]; timer[0] += 1
            for v in adj[u]:
                if v == p:
                    continue
                if v in tin:
                    low[u] = min(low[u], tin[v])
                else:
                    dfs(v, u); low[u] = min(low[u], low[v])
                    if low[v] > tin[u]:
                        bridges.append((min(u, v), max(u, v)))
        for s in range(n):
            if s not in tin:
                dfs(s, -1)
        return bridges

    while length < P["max_len"]:
        D = peak_dists()
        detour = float(np.mean((D[:, :npeaks] / np.where(straight == 0, 1, straight))[iu]))
        cov_share = float(X[covered, 2].sum() / total)
        bridges = bridge_km_on_paths()
        bridge_set = set(bridges)
        # 2-edge-connected components and bridge tree
        badj=[[] for _ in range(n)]
        for a,b in chosen:
            if (min(a,b),max(a,b)) in bridge_set: continue
            badj[a].append(b); badj[b].append(a)
        comp=[-1]*n; nc=0
        for s0 in range(n):
            if comp[s0]>=0: continue
            stack=[s0]; comp[s0]=nc
            while stack:
                u=stack.pop()
                for v in badj[u]:
                    if comp[v]<0: comp[v]=nc; stack.append(v)
            nc+=1
        tadj=[[] for _ in range(nc)]
        for a,b in bridges:
            km=math.dist(T[a],T[b]); tadj[comp[a]].append((comp[b],km)); tadj[comp[b]].append((comp[a],km))
        comp_peaks=[0]*nc
        for i in range(npeaks): comp_peaks[comp[i]]+=1
        # parent/depth/subtree peaks for each tree (root at comp of peak0 side components separately)
        parent=[-1]*nc; pw=[0.0]*nc; depth=[0]*nc; sub=comp_peaks[:]
        for s0 in range(nc):
            if parent[s0]!=-1 or s0==0 and False: continue
            if any(parent[x]!=-1 for x in [s0]): continue
            order=[s0]; parent[s0]=s0
            for u in order:
                for v,km in tadj[u]:
                    if parent[v]==-1:
                        parent[v]=u; pw[v]=km; depth[v]=depth[u]+1; order.append(v)
            for u in reversed(order):
                if parent[u]!=u: sub[parent[u]]+=sub[u]
        def bridge_gain(a,b):
            ca,cb=comp[a],comp[b]
            if ca==cb: return 0.0
            # lift to LCA collecting bridge km that separate peaks
            gain=0.0; x,y=ca,cb
            # check same tree: roots
            def root(z):
                while parent[z]!=z: z=parent[z]
                return z
            if root(ca)!=root(cb): return 0.0
            while depth[x]>depth[y]:
                if 0<sub[x]<npeaks: gain+=pw[x]
                x=parent[x]
            while depth[y]>depth[x]:
                if 0<sub[y]<npeaks: gain+=pw[y]
                y=parent[y]
            while x!=y:
                if 0<sub[x]<npeaks: gain+=pw[x]
                if 0<sub[y]<npeaks: gain+=pw[y]
                x=parent[x]; y=parent[y]
            return gain
        # uncovered population weight per cell
        w = np.where(covered, 0.0, X[:, 2] / total)
        cov_gain = cover @ w  # per candidate
        # shortlist by coverage gain per km plus peak-core edges
        avail = np.array([(e not in chosen_set) and (e[0] in connected or e[1] in connected) for e in cand])
        proxy = np.where(avail, cov_gain / np.maximum(elen, 0.3), -1)
        shortlist = list(np.argsort(-proxy)[:160])
        # also consider short edges between peaks / near peaks for detour
        core = [i for i, e in enumerate(cand)
                if avail[i] and e[0] < npeaks and elen[i] < 6.0]
        shortlist += sorted(core, key=lambda i: elen[i])[:80]
        bg = [(bridge_gain(cand[i][0], cand[i][1]) / max(elen[i], 0.3), i)
              for i in range(len(cand)) if avail[i]]
        shortlist += [i for g, i in sorted(bg, reverse=True)[:80] if g > 0]
        shortlist = sorted(set(shortlist))
        # bridge path gains: BFS tree over bridge-components is complex;
        # proxy: bridge km incident to path via bridge adjacency between components
        cov_target = 0.68 + 0.045 * max(0.0, math.log10(total / 3e6))
        best_i, best_score = None, (0.30 if cov_share < cov_target else 1.0)
        Dp = D[:, :npeaks]
        for i in shortlist:
            if not avail[i]:
                continue
            a, b = cand[i]; d = elen[i]
            # detour after adding edge a-b
            via1 = D[:, a][:, None] + d + D[:, b][None, :]
            via2 = D[:, b][:, None] + d + D[:, a][None, :]
            newD = np.minimum(Dp, np.minimum(via1, via2))
            det2 = float(np.mean((newD / np.where(straight == 0, 1, straight))[iu]))
            # bridge gain proxy: bridges whose removal the cycle causes.
            # Count bridge km on any path: approximate by bridges incident
            # to the a/b sides via a quick DFS path in current graph.
            gain = pop_factor * (P["w_cov"] * cov_gain[i]
                    + P["w_det"] * max(detour - det2, 0.0)
                    + P["w_cut"] * bridge_gain(a, b) / max(length, 1.0))
            score = gain / (d ** P["alpha"])
            if score > best_score:
                best_score, best_i = score, i
        if best_i is None:
            break
        e = cand[best_i]
        chosen.append(e); chosen_set.add(e); connected.add(e[0]); connected.add(e[1])
        covered |= cover[best_i]; length += float(elen[best_i])

    def peak_bridge_km(edge_list):
        saved = chosen
        globals_chosen = None
        # temporarily swap via closure list mutation
        orig = chosen[:]
        chosen[:] = edge_list
        br = bridge_km_on_paths()
        chosen[:] = orig
        bset = set(br)
        badj = [[] for _ in range(n)]
        for a, b in edge_list:
            if (min(a, b), max(a, b)) in bset:
                continue
            badj[a].append(b); badj[b].append(a)
        comp = [-1] * n; nc = 0
        for s0 in range(n):
            if comp[s0] >= 0:
                continue
            stack = [s0]; comp[s0] = nc
            while stack:
                u = stack.pop()
                for v in badj[u]:
                    if comp[v] < 0:
                        comp[v] = nc; stack.append(v)
            nc += 1
        tadj = [[] for _ in range(nc)]
        for a, b in br:
            km = math.dist(T[a], T[b])
            tadj[comp[a]].append((comp[b], km)); tadj[comp[b]].append((comp[a], km))
        held = [0] * nc
        for i in range(npeaks):
            held[comp[i]] += 1
        total_km = 0.0; parent = [-1] * nc
        for s0 in range(nc):
            if parent[s0] != -1:
                continue
            order = [s0]; parent[s0] = s0; pw = {s0: 0.0}
            for u in order:
                for v, km in tadj[u]:
                    if parent[v] == -1:
                        parent[v] = u; pw[v] = km; order.append(v)
            sub = {u: held[u] for u in order}
            for u in reversed(order):
                if parent[u] != u:
                    if 0 < sub[u] < npeaks:
                        total_km += pw[u]
                    sub[parent[u]] += sub[u]
        return total_km

    # --- prune: remove edges whose loss per km saved is smallest ---
    for _ in range(90):
        counts = np.zeros(len(X), dtype=int)
        for e in chosen:
            counts += cover[emap[e]]
        D = peak_dists(); Dp = D[:, :npeaks]
        detour = float(np.mean((Dp / np.where(straight == 0, 1, straight))[iu]))
        cov_share = float(X[counts > 0, 2].sum() / total)
        if cov_share < 0.66 or detour > 1.40:
            break
        bridges_now = set(bridge_km_on_paths())
        deg = [0] * n
        for a, b in chosen:
            deg[a] += 1; deg[b] += 1
        cands = []
        for e in chosen:
            a, b = e
            leaf = (deg[a] == 1 and a >= npeaks) or (deg[b] == 1 and b >= npeaks)
            if e in bridges_now and not leaf:
                continue
            uniq = float(X[(counts == 1) & cover[emap[e]], 2].sum() / total)
            cands.append((uniq / max(math.dist(T[a], T[b]), 0.3), e, uniq))
        if not cands:
            break
        cands.sort()
        best_e, best_loss = None, 1e9
        for _, e, uniq in cands[:22]:
            trial = [x for x in chosen if x != e]
            rows, cols, vals = [], [], []
            for a, b in trial:
                d = math.dist(T[a], T[b]); rows += [a, b]; cols += [b, a]; vals += [d, d]
            G = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
            D2 = sp_dijkstra(G, indices=list(range(npeaks)))[:, :npeaks]
            if not np.isfinite(D2).all():
                continue
            det2 = float(np.mean((D2 / np.where(straight == 0, 1, straight))[iu]))
            # bridge increase approx: bridges in trial separating peaks
            cut_now = peak_bridge_km(chosen) / max(length, 1.0)
            cut_trial = peak_bridge_km(trial) / max(length - math.dist(T[e[0]], T[e[1]]), 1.0)
            loss = (P["w_cov"] * uniq + P["w_det"] * max(det2 - detour, 0.0)
                    + P["w_cut"] * max(cut_trial - cut_now, 0.0)) * pop_factor
            loss_per_km = loss / max(math.dist(T[e[0]], T[e[1]]), 0.3)
            if loss_per_km < best_loss:
                best_loss, best_e = loss_per_km, e
        if best_e is None or best_loss > 0.85:
            break
        chosen.remove(best_e); chosen_set.discard(best_e)
        length -= math.dist(T[best_e[0]], T[best_e[1]])
    return {"nodes": [list(map(float, p)) for p in T],
            "links": [[int(a), int(b)] for a, b in chosen],
            "peaks": list(range(npeaks))}


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    json.dump(build(city), open(sys.argv[2], "w"))
