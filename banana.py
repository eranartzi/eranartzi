"""Train a tabular Q-learning agent to collect bananas, then draw its run as the profile banner.

    python banana.py        # writes banner-light.svg and banner-dark.svg

Yellow banana: +1. Blue banana: -1. Thirteen yellows and the board is solved.
"""
import random

W, H = 36, 7                    # board size, in squares
YELLOW, BLUE = 13, 24           # bananas per board
MOVES = [(0, -1), (1, 0), (0, 1), (-1, 0)]
GAMMA, ALPHA, STEP_COST = 0.9, 0.2, 0.01
EPISODES, MAX_STEPS = 40000, 300
BOARD_SEED = 2019


def new_board(rng):
    cells = [(x, y) for x in range(W) for y in range(H) if (x, y) != (0, 3)]
    picked = rng.sample(cells, YELLOW + BLUE)
    return (0, 3), set(picked[:YELLOW]), set(picked[YELLOW:])


def nearest(pos, yellow):
    return min(yellow, key=lambda c: (abs(c[0] - pos[0]) + abs(c[1] - pos[1]), c))


def observe(pos, target, blue, last):
    """What the agent sees: the offset to its target, which neighbours are blue or wall, its last move."""
    x, y = pos
    tx, ty = target
    blocked = 0
    for i, (dx, dy) in enumerate(MOVES):
        n = (x + dx, y + dy)
        if n in blue or not (0 <= n[0] < W and 0 <= n[1] < H):
            blocked |= 1 << i
    return tx - x, ty - y, blocked, last


def step(pos, action, yellow, blue):
    dx, dy = MOVES[action]
    pos = (min(max(pos[0] + dx, 0), W - 1), min(max(pos[1] + dy, 0), H - 1))
    reward = -STEP_COST
    if pos in yellow:
        yellow.remove(pos)
        reward += 1
    elif pos in blue:
        blue.remove(pos)
        reward -= 1
    return pos, reward


def train(rng):
    q = {}
    for episode in range(EPISODES):
        eps = max(0.05, 1 - episode / (EPISODES * 0.6))
        pos, yellow, blue = new_board(rng)
        target = nearest(pos, yellow)
        s = observe(pos, target, blue, None)
        for _ in range(MAX_STEPS):
            qs = q.setdefault(s, [0.0] * 4)
            a = rng.randrange(4) if rng.random() < eps else qs.index(max(qs))
            pos, r = step(pos, a, yellow, blue)
            if not yellow:
                qs[a] += ALPHA * (r - qs[a])
                break
            if target not in yellow:
                target = nearest(pos, yellow)
            s = observe(pos, target, blue, a)
            qs[a] += ALPHA * (r + GAMMA * max(q.get(s, [0.0] * 4)) - qs[a])
    return q


def play(q, board):
    """Follow the greedy policy. Returns the path as (square, expected value, score so far)."""
    pos, yellow, blue = board[0], set(board[1]), set(board[2])
    target, a = nearest(pos, yellow), None
    score, path = 0, []
    for _ in range(MAX_STEPS):
        qs = q.get(observe(pos, target, blue, a), [0.0] * 4)
        path.append((pos, max(qs), score))
        a = qs.index(max(qs))
        pos, r = step(pos, a, yellow, blue)
        score += round(r + STEP_COST)
        if not yellow:
            path.append((pos, 1.0, score))
            break
        if target not in yellow:
            target = nearest(pos, yellow)
    return path, not yellow


# ---------------------------------------------------------------- drawing

THEMES = {
    "light": dict(ink="#1f2328", muted="#59636e", empty="#ebedf0", yellow="#f2b600", yedge="#8a5a00",
                  blue="#2f81f7", bedge="#0b3d91", eye="#ffffff",
                  green=["#9be9a8", "#40c463", "#30a14e", "#216e39"]),
    "dark": dict(ink="#f0f6fc", muted="#9198a1", empty="#1b2028", yellow="#ffd33d", yedge="#7a5200",
                 blue="#4c9aff", bedge="#0b2f6b", eye="#0d1117",
                 green=["#0e4429", "#006d32", "#26a641", "#39d353"]),
}
PITCH, CELL, LEFT, TOP = 33, 28, 8, 104
SEC_PER_STEP, HOLD = 0.14, 4.0
BANANA = "M-8.5,-7.5 C-9,3 -1,9.5 8.5,6.5 C10,6 10,3.6 8.4,3.4 C2,3.4 -3.6,0 -5.6,-8 C-6,-9.4 -8.4,-9.2 -8.5,-7.5 Z"


def centre(c):
    return LEFT + c[0] * PITCH + CELL / 2, TOP + c[1] * PITCH + CELL / 2


def draw(path, board, t):
    total = (len(path) - 1) * SEC_PER_STEP + HOLD
    pct = lambda i: f"{100 * i * SEC_PER_STEP / total:.2f}%"
    css, body = [], []

    first = {}
    for i, (c, v, _) in enumerate(path):
        first.setdefault(c, (i, v))
    values = sorted(v for _, v in first.values())
    level = lambda v: min(3, 4 * sum(u < v for u in values) // len(values))

    for x in range(W):
        for y in range(H):
            cx, cy = centre((x, y))
            rect = f'<rect x="{cx - CELL / 2:g}" y="{cy - CELL / 2:g}" width="{CELL}" height="{CELL}" rx="5" '
            body.append(rect + f'fill="{t["empty"]}"/>')
            if (x, y) in first:
                i, v = first[(x, y)]
                body.append(rect + f'fill="{t["green"][level(v)]}" class="a" style="animation-name:t{i}"/>')
                css.append(f"@keyframes t{i}{{0%,{pct(max(i - .6, 0))}{{opacity:0}}{pct(i + .01)},100%{{opacity:1}}}}")

    def banana(c, fill, edge, extra=""):
        cx, cy = centre(c)
        body.append(f'<g transform="translate({cx:g} {cy:g}) scale(1.25)"><path d="{BANANA}" fill="{fill}" '
                    f'stroke="{edge}" stroke-width="1.1" stroke-linejoin="round"{extra}/></g>')

    for c in sorted(board[2]):
        banana(c, t["blue"], t["bedge"])
    for c in sorted(board[1]):
        i = first[c][0]
        banana(c, t["yellow"], t["yedge"], f' class="a" style="animation-name:b{i}"')
        css.append(f"@keyframes b{i}{{0%,{pct(i - .5)}{{opacity:1}}{pct(i)},100%{{opacity:0}}}}")

    # the agent
    frames = "".join(f"{pct(i)}{{transform:translate({centre(c)[0]:g}px,{centre(c)[1]:g}px)}}"
                     for i, (c, _, _) in enumerate(path))
    ex, ey = centre(path[-1][0])
    css.append(f"@keyframes go{{{frames}100%{{transform:translate({ex:g}px,{ey:g}px)}}}}")
    body.append(f'<g class="a" style="animation-name:go;transform:translate({ex:g}px,{ey:g}px)">'
                f'<circle r="13" fill="{t["ink"]}"/><circle cx="-4.5" cy="-2" r="2.8" fill="{t["eye"]}"/>'
                f'<circle cx="4.5" cy="-2" r="2.8" fill="{t["eye"]}"/></g>')

    # the score
    right = LEFT + (W - 1) * PITCH + CELL
    changes = [(i, s) for i, (_, _, s) in enumerate(path) if i == 0 or s != path[i - 1][2]]
    for k, (i, s) in enumerate(changes):
        last = k == len(changes) - 1
        end = "" if last else f"{pct(changes[k + 1][0] - .01)}{{opacity:1}}{pct(changes[k + 1][0])},"
        start = "" if i == 0 else f"0%,{pct(i - .01)}{{opacity:0}}"
        css.append(f"@keyframes s{k}{{{start}{pct(i)}{{opacity:1}}{end}100%{{opacity:{int(last)}}}}}")
        body.append(f'<text x="{right}" y="68" text-anchor="end" class="n a" '
                    f'style="animation-name:s{k};opacity:{int(last)}">{s:+d}</text>')

    w, h = LEFT * 2 + (W - 1) * PITCH + CELL, TOP + (H - 1) * PITCH + CELL + 8
    font = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-labelledby="d">'
            f'<title id="d">eranartzi. An agent crosses a contribution graph, collecting '
            f'{YELLOW} yellow bananas and avoiding the blue ones.</title>'
            f'<style>text{{font-family:{font};fill:{t["ink"]};font-weight:700}}'
            f'.h{{font-size:60px;letter-spacing:-1.8px}}.n{{font-size:60px;font-variant-numeric:tabular-nums}}'
            f'@media(prefers-reduced-motion:no-preference){{.a{{animation:{total:.2f}s linear infinite}}}}'
            f'{"".join(css)}</style>'
            f'<text x="{LEFT}" y="68" class="h">eranartzi</text>{"".join(body)}</svg>\n')


if __name__ == "__main__":
    q = train(random.Random(0))

    test = random.Random(1)
    runs = [play(q, new_board(test)) for _ in range(1000)]
    solved = sum(done and path[-1][2] == YELLOW for path, done in runs)
    print(f"perfect runs on 1000 unseen boards: {solved}")

    board = new_board(random.Random(BOARD_SEED))
    path, done = play(q, board)
    print(f"banner board: score {path[-1][2]:+d}, {len(path) - 1} steps, finished={done}")
    if not done:
        raise SystemExit("The agent got stuck on this board. Pick another BOARD_SEED.")
    for name, theme in THEMES.items():
        with open(f"banner-{name}.svg", "w") as f:
            f.write(draw(path, board, theme))
