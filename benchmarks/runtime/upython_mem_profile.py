import gc, sys, os, time, math

def get_rss_kb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except:
        pass
    return 0

def az(n):
    return [0.0] * n

def ac(a):
    return [x for x in a]

class R:
    def __init__(s, sd=42):
        s.st = sd & 0xFFFFFFFF
    def _n(s):
        s.st = (s.st * 1103515245 + 12345) & 0x7FFFFFFF
        return s.st
    def u(s):
        return (s._n() + 1) / (0x7FFFFFFF + 2.0)
    def g(s, mu=0, si=1):
        u1 = s.u()
        u2 = s.u()
        return mu + si * math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)

def f_id(s):
    return ac(s)

def f_ma(s, w):
    n = len(s)
    r = az(n)
    h = w // 2
    for i in range(n):
        lo = max(0, i - h)
        hi = min(n, i + h + 1)
        r[i] = sum(s[lo:hi]) / (hi - lo)
    return r

def f_gn(s, si):
    rn = R(42)
    return [s[i] + rn.g(0, si) for i in range(len(s))]

def hd(s, lv):
    co = []
    c = ac(s)
    for _ in range(lv):
        n = len(c)
        if n < 2:
            break
        h = n // 2
        a = az(h)
        d = az(h)
        sq = math.sqrt(2)
        for j in range(h):
            a[j] = (c[2*j] + c[2*j+1]) / sq
            d[j] = (c[2*j] - c[2*j+1]) / sq
        co.append(d)
        c = a
    co.append(c)
    co.reverse()
    return co

def hr(co):
    c = co[0]
    for k in range(1, len(co)):
        d = co[k]
        n = len(c)
        r = az(n * 2)
        sq = math.sqrt(2)
        for j in range(n):
            r[2*j] = (c[j] + d[j]) / sq
            r[2*j+1] = (c[j] - d[j]) / sq
        c = r
    return c

def f_wd(s, lv=4):
    ol = len(s)
    n = 1
    while n < ol:
        n *= 2
    p = s + [s[-1]] * (n - ol) if n > ol else ac(s)
    co = hd(p, lv)
    fi = co[-1]
    se = sorted([abs(x) for x in fi])[len(fi)//2] / 0.6745
    th = se * math.sqrt(2 * math.log(max(n, 2)))
    nc = [co[0]]
    for i in range(1, len(co)):
        nc.append([(0 if abs(v) <= th else v - th if v > 0 else v + th) for v in co[i]])
    return hr(nc)[:ol]

def f_w1(s, lv=4):
    ol = len(s)
    n = 1
    while n < ol:
        n *= 2
    p = s + [s[-1]] * (n - ol) if n > ol else ac(s)
    co = hd(p, lv)
    co[-1] = az(len(co[-1]))
    return hr(co)[:ol]

def f_wn(s, lv=4):
    ol = len(s)
    n = 1
    while n < ol:
        n *= 2
    p = s + [s[-1]] * (n - ol) if n > ol else ac(s)
    co = hd(p, lv)
    nc = [co[0]]
    for i in range(1, len(co)):
        nc.append(az(len(co[i])))
    return hr(nc)[:ol]

def f_bw(s, co, od, bt):
    wc = math.tan(math.pi * co / 2)
    scs = []
    if od == 2:
        a0 = 1 + math.sqrt(2) * wc + wc * wc
        if bt == "low":
            b = [wc*wc/a0, 2*wc*wc/a0, wc*wc/a0]
        else:
            b = [1/a0, -2/a0, 1/a0]
        a = [1, (2*(wc*wc-1))/a0, (1-math.sqrt(2)*wc+wc*wc)/a0]
        scs = [(b, a)]
    elif od == 4:
        for k in range(2):
            ag = math.pi * (2*k+od+1) / (2*od)
            re = math.cos(ag)
            a0 = 1 - 2*re*wc + wc*wc
            if bt == "low":
                b = [wc*wc/a0, 2*wc*wc/a0, wc*wc/a0]
            else:
                b = [1/a0, -2/a0, 1/a0]
            a = [1, (2*(wc*wc-1))/a0, (1+2*re*wc+wc*wc)/a0]
            scs.append((b, a))
    r = ac(s)
    for (b, a) in scs:
        n = len(r)
        y = az(n)
        for i in range(n):
            y[i] = b[0] * r[i]
            if i >= 1:
                y[i] += b[1] * r[i-1] - a[1] * y[i-1]
            if i >= 2:
                y[i] += b[2] * r[i-2] - a[2] * y[i-2]
        z = az(n)
        for i in range(n-1, -1, -1):
            z[i] = b[0] * y[i]
            if i < n-1:
                z[i] += b[1] * y[i+1] - a[1] * z[i+1]
            if i < n-2:
                z[i] += b[2] * y[i+2] - a[2] * z[i+2]
        r = z
    return r

def f_md(s, ks):
    if ks % 2 == 0:
        ks += 1
    n = len(s)
    h = ks // 2
    r = az(n)
    for i in range(n):
        lo = max(0, i - h)
        hi = min(n, i + h + 1)
        w = sorted(s[lo:hi])
        r[i] = w[len(w) // 2]
    return r

def f_sg(s, wl, po):
    if wl % 2 == 0:
        wl += 1
    n = len(s)
    if n < wl:
        return ac(s)
    h = wl // 2
    r = ac(s)
    o = min(po, wl - 1)
    J = []
    for i in range(-h, h + 1):
        row = [1.0]
        for k in range(1, o + 1):
            row.append(row[k - 1] * i)
        J.append(row)
    nc2 = o + 1
    nr = wl
    JtJ = []
    for i in range(nc2):
        row = []
        for j in range(nc2):
            ss = 0.0
            for r2 in range(nr):
                ss += J[r2][i] * J[r2][j]
            row.append(ss)
        JtJ.append(row)
    aug = []
    for i in range(nc2):
        row = []
        for j in range(nc2):
            row.append(JtJ[i][j])
        for j in range(nc2):
            row.append(1.0 if j == i else 0.0)
        aug.append(row)
    for c2 in range(nc2):
        mx = c2
        for rw in range(c2 + 1, nc2):
            if abs(aug[rw][c2]) > abs(aug[mx][c2]):
                mx = rw
        aug[c2], aug[mx] = aug[mx], aug[c2]
        pv = aug[c2][c2]
        if abs(pv) < 1e-15:
            continue
        for j in range(2 * nc2):
            aug[c2][j] /= pv
        for rw in range(nc2):
            if rw == c2:
                continue
            f = aug[rw][c2]
            for j in range(2 * nc2):
                aug[rw][j] -= f * aug[c2][j]
    inv = []
    for i in range(nc2):
        row = []
        for j in range(nc2):
            row.append(aug[i][nc2 + j])
        inv.append(row)
    sg = []
    for k in range(nr):
        ss = 0.0
        for j in range(nc2):
            ss += inv[0][j] * J[k][j]
        sg.append(ss)
    for i in range(h, n - h):
        ss = 0.0
        for k in range(nr):
            ss += sg[k] * s[i - h + k]
        r[i] = ss
    return r

def f_wi(s, ms):
    n = len(s)
    h = ms // 2
    df = [s[i+1] - s[i] for i in range(n - 1)]
    nv = sum(d * d for d in df) / (2 * len(df)) if df else 1
    r = az(n)
    for i in range(n):
        lo = max(0, i - h)
        hi = min(n, i + h + 1)
        w = s[lo:hi]
        lm = sum(w) / len(w)
        lv = sum((x - lm) ** 2 for x in w) / len(w)
        if lv > nv:
            r[i] = lm + (lv - nv) / lv * (s[i] - lm)
        else:
            r[i] = lm
    return r

def f_qt(s, p):
    return [round(x, p) for x in s]

FS = [
    ("Original", "No-op", lambda s: f_id(s)),
    ("MovingAvg_W5", "Smoothing", lambda s: f_ma(s, 5)),
    ("MovingAvg_W10", "Smoothing", lambda s: f_ma(s, 10)),
    ("Gaussian_Sigma0.5", "Noise Injection", lambda s: f_gn(s, 0.5)),
    ("Gaussian_Sigma1.0", "Noise Injection", lambda s: f_gn(s, 1.0)),
    ("Gaussian_Sigma2.0", "Noise Injection", lambda s: f_gn(s, 2.0)),
    ("Wavelet_Denoise", "Wavelet", lambda s: f_wd(s, 4)),
    ("Wavelet_Notch_d1", "Wavelet", lambda s: f_w1(s, 4)),
    ("Wavelet_Notch_Naive", "Wavelet", lambda s: f_wn(s, 4)),
    ("Butterworth_LP_0.3", "IIR", lambda s: f_bw(s, 0.3, 4, "low")),
    ("Butterworth_LP_0.1", "IIR", lambda s: f_bw(s, 0.1, 2, "low")),
    ("Butterworth_HP_0.5", "IIR", lambda s: f_bw(s, 0.5, 2, "high")),
    ("Median_K5", "Non-linear", lambda s: f_md(s, 5)),
    ("Median_K11", "Non-linear", lambda s: f_md(s, 11)),
    ("SavGol_W11_P3", "Polynomial", lambda s: f_sg(s, 11, 3)),
    ("SavGol_W21_P3", "Polynomial", lambda s: f_sg(s, 21, 3)),
    ("Wiener_K3", "Statistical", lambda s: f_wi(s, 3)),
    ("Quantization_P1", "Quantization", lambda s: f_qt(s, 1)),
]

def gs(n, sd=42):
    rn = R(sd)
    s = [0.0] * n
    c = 0
    for i in range(n):
        c += rn.g() * 0.01
        s[i] = c
    return s

ags = sys.argv[1:]
od = ags[0] if ags else "."
try:
    os.makedirs(od)
except:
    pass

sls = [128, 512, 1024]
bl = get_rss_kb()
gc.collect()
ba = gc.mem_alloc()
print("UPYTHON_BASELINE_RSS_KB=" + str(bl))
print("UPYTHON_BASELINE_GCALLOC=" + str(ba))

rs = []
for N in sls:
    sig = gs(N, 42)
    for nm, cat, fn in FS:
        gc.collect()
        time.sleep_ms(10)
        rb = get_rss_kb()
        gb = gc.mem_alloc()
        fn(sig)
        ra = get_rss_kb()
        ga = gc.mem_alloc()
        gc.collect()
        d = max(0, ra - rb)
        gd = max(0, ga - gb)
        print("  %-25s N=%4d RSS=%6d delta=%4d gc=%6d" % (nm, N, ra, d, gd))
        rs.append("%s,%s,%s,%d,%d,%d,%d,%d,%d" % ("micropython", nm, cat, N, bl, ra, d, gd, round(gd / 1024)))

cp = od + "/memory_results_micropython.csv"
with open(cp, "w") as f:
    f.write("runtime,filter_name,category,N,baseline_rss_kb,rss_after_kb,rss_delta_kb,gc_delta_bytes,gc_delta_kb\n")
    for row in rs:
        f.write(row + "\n")
print("Saved to " + cp)
