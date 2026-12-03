#!/usr/bin/env python3
"""Original sound for the autoroles video (all synthesised, no samples, no music licence needed).

Usage: python3 sound.py out.wav
Then:  python3 tools/finish_audio.py silent.mp4 out.wav final.mp4

138.46 BPM (26 video frames a beat) Eb-minor Jersey club (Ebm - Cb - Gb - Db): the bouncing club kick pattern
(1, 2, 3, 3-and, 4 with a triplet pickup at the end of every second bar), claps on 2 and 4, an off-beat open hat,
a high pitched "squeak" motif, wide detuned-saw chord stabs, a sine sub and a soft FM-pluck lead.
Shots in beats, as in index.html: hook 0-8, turn 8-12, command 12-22, result 22-31, fact 31-38, end 38-46 (19.933 s).

- hook: only the chord stabs and the squeak, muffled behind a low-pass with a thin kick; for each of the four joins a
  door blip, a send pop for teo's command and the same reply chime, a little lower each time (it gets tiring),
  and a sagging two-note pluck on "4 roles by hand."
- turn: a sticker slap as the name badge lands, then a felt-marker squeak for each stroke of "Member".
- command: the full club groove drops in, key ticks while teo types, a send pop, a bright rising reply chime.
- result: a door blip for juno's join, then a pop and a sparkle as the Member role lands on her card.
- fact: a send pop and a low two-note buzz for the refused Mods role.
- end: a stab chord as the logo lands, a lead flourish, ending on a rolled Ebm(add9) that rings to the end.
"""
import sys, wave
import numpy as np
from scipy.signal import butter, sosfilt

SR = 48000
FPS = 60
BEAT = 26 / FPS
TOTAL_BEATS = 46
DUR = TOTAL_BEATS * BEAT
N = int(round(SR * DUR))
rng = np.random.default_rng(1203)

music = np.zeros((N, 2))   # chords, bass, lead, squeak (filtered in the hook)
drums = np.zeros((N, 2))   # full drums (from the command shot)
fx = np.zeros((N, 2))      # sound effects, never filtered


def at(b):
    return b * BEAT


def add(buf, t0, sig, gain=1.0, pan=0.0):
    i = int(round(t0 * SR))
    if i >= N or i + len(sig) <= 0:
        return
    if i < 0:
        sig = sig[-i:]
        i = 0
    sig = sig[: N - i] * gain
    buf[i:i + len(sig), 0] += sig * np.sqrt((1 - pan) / 2) * 1.414
    buf[i:i + len(sig), 1] += sig * np.sqrt((1 + pan) / 2) * 1.414


def lp(x, f, order=2):
    return sosfilt(butter(order, f, 'low', fs=SR, output='sos'), x)


def hp(x, f, order=2):
    return sosfilt(butter(order, f, 'high', fs=SR, output='sos'), x)


def bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], 'band', fs=SR, output='sos'), x)


def midi(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def tt(dur):
    return np.arange(int(SR * dur)) / SR


def env(n, a=0.003, d=0.2):
    t = np.arange(n) / SR
    return np.minimum(1, t / a) * np.exp(-t / d)


# ---------------- instruments ----------------
def kick(dur=0.32, punch=1.0):
    t = tt(dur)
    f = 48 + 110 * np.exp(-t / 0.035) * punch
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = np.sin(ph) * np.exp(-t / 0.16)
    click = hp(rng.standard_normal(len(t)), 2500) * np.exp(-t / 0.004) * 0.25
    return np.tanh((s + click) * 1.6)


def clap():
    t = tt(0.3)
    n = rng.standard_normal(len(t))
    e = np.zeros(len(t))
    for k, d in enumerate((0, 0.009, 0.018, 0.026)):
        i = int(d * SR)
        e[i:] += np.exp(-(t[: len(t) - i]) / (0.012 if k < 3 else 0.11))
    return bp(n, 900, 5200) * e * 0.6


def hat(open_=False):
    t = tt(0.25 if open_ else 0.06)
    n = hp(rng.standard_normal(len(t)), 7000)
    return n * np.exp(-t / (0.07 if open_ else 0.014)) * 0.5


def squeak(m, dur=0.09):
    """The club 'bed squeak': a short sine with a fast upward pitch flick."""
    t = tt(dur)
    f = midi(m) * (1 + 0.12 * (1 - np.exp(-t / 0.012)))
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * env(len(t), 0.002, 0.035)


def saw(f, t):
    return 2 * ((f * t) % 1.0) - 1


def stab(notes, dur=0.22):
    t = tt(dur)
    s = np.zeros(len(t))
    for m in notes:
        for det in (-0.12, 0.0, 0.12):
            s += saw(midi(m) * 2 ** (det / 12), t + rng.uniform(0, 0.01))
    s = lp(s / (len(notes) * 3), 3800)
    return s * env(len(t), 0.004, 0.11)


def sub(m, dur):
    t = tt(dur)
    s = np.sin(2 * np.pi * midi(m) * t)
    return np.tanh(s * 1.4) * env(len(t), 0.006, dur * 0.7)


def pluck(m, dur=0.35, bright=1.0):
    """Soft FM pluck for the lead."""
    t = tt(dur)
    f = midi(m)
    mod = np.sin(2 * np.pi * f * 2 * t) * 2.2 * bright * np.exp(-t / 0.08)
    return np.sin(2 * np.pi * f * t + mod) * env(len(t), 0.002, 0.16)


# ---------------- effects ----------------
def blip(m1, m2, dur=0.16):
    """Door blip for a join: two quick rising sine notes."""
    a = np.sin(2 * np.pi * midi(m1) * tt(dur / 2)) * env(int(SR * dur / 2), 0.002, 0.05)
    b = np.sin(2 * np.pi * midi(m2) * tt(dur)) * env(int(SR * dur), 0.002, 0.07)
    return np.concatenate([a, b])


def pop(f=800):
    t = tt(0.07)
    fr = f * (1 + 1.4 * np.exp(-t / 0.008))
    return np.sin(2 * np.pi * np.cumsum(fr) / SR) * env(len(t), 0.001, 0.018)


def tick():
    t = tt(0.025)
    return bp(rng.standard_normal(len(t)), 2500, 7000) * np.exp(-t / 0.004) * 0.7


def chime(m, dur=0.6):
    t = tt(dur)
    f = midi(m)
    s = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t / 0.08)
    return s * env(len(t), 0.002, 0.25)


def sparkle(base=84, n=6, gap=0.035):
    out = np.zeros(int(SR * (n * gap + 0.5)))
    for k in range(n):
        c = chime(base + [0, 3, 7, 10, 12, 15, 19][k % 7], 0.4) * (0.9 - k * 0.08)
        i = int(k * gap * SR)
        out[i:i + len(c)] += c[: len(out) - i]
    return out


def thud():
    t = tt(0.25)
    f = 70 + 60 * np.exp(-t / 0.02)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.08)


def buzz(m, dur=0.2):
    t = tt(dur)
    s = np.sign(np.sin(2 * np.pi * midi(m) * t)) * 0.5 + saw(midi(m), t) * 0.5
    return lp(s, 1500) * env(len(t), 0.004, dur * 0.6)


def slap():
    t = tt(0.12)
    n = bp(rng.standard_normal(len(t)), 300, 3500) * np.exp(-t / 0.02)
    return n + thud()[: len(t)] * 0.6


def marker(dur):
    """Felt-marker squeak: band-passed noise with a wobbling centre."""
    t = tt(dur)
    n = rng.standard_normal(len(t))
    out = np.zeros(len(t))
    seg = int(0.02 * SR)
    for i in range(0, len(t), seg):
        c = 2600 + 900 * np.sin(2 * np.pi * 7 * t[i]) + rng.uniform(-200, 200)
        out[i:i + seg] = bp(n[i:i + seg + 400], c * 0.8, c * 1.25)[: len(out[i:i + seg])]
    e = np.minimum(1, t / 0.02) * np.minimum(1, (dur - t) / 0.03)
    return out * e * 0.6


def swell(dur):
    t = tt(dur)
    n = bp(rng.standard_normal(len(t)), 600, 6000)
    return n * (t / dur) ** 2.5 * 0.5


# ---------------- harmony ----------------
# Ebm - Cb - Gb - Db, one chord per bar (4 beats)
CHORDS = [(63, 66, 70), (63, 66, 71), (61, 66, 70), (61, 65, 68)]
ROOTS = [39, 35, 42, 37]          # Eb1.. Cb1, Gb1, Db1 (sub)
PENTA = [63, 66, 68, 70, 73, 75, 78]   # Eb minor pentatonic


def groove(b0, b1, full=True):
    """Lay the groove from beat b0 to b1 (absolute beats)."""
    for bar in range(int(b0) // 4, int(np.ceil(b1 / 4))):
        cb = bar * 4
        ch = CHORDS[bar % 4]
        root = ROOTS[bar % 4]
        # chord stabs: club rhythm on the and-of-1, 2-and, 4
        for ob in (0.5, 1.5, 2.75, 3.5):
            b = cb + ob
            if b0 <= b < b1:
                add(music, at(b), stab(ch, 0.2), 0.32, rng.uniform(-0.25, 0.25))
        # squeak motif
        for ob, m in ((0.25, 87), (1.25, 87), (2.25, 90), (3.0, 85)):
            b = cb + ob
            if b0 <= b < b1:
                add(music, at(b), squeak(m), 0.16, 0.35)
        # sub on the kicks
        for ob, d in ((0, 0.9), (2, 0.6), (2.5, 0.4), (3, 0.9)):
            b = cb + ob
            if b0 <= b < b1:
                add(music, at(b), sub(root + 12, at(d)), 0.5)
        if not full:
            continue
        kicks = [0, 1, 2, 2.5, 3] if bar % 2 == 0 else [0, 1, 2, 2.5, 3, 3 + 1 / 3, 3 + 2 / 3]
        for ob in kicks:
            b = cb + ob
            if b0 <= b < b1:
                add(drums, at(b), kick(punch=1.0 if ob == int(ob) else 0.7), 0.85 if ob == int(ob) else 0.6)
        for ob in (1, 3):
            b = cb + ob
            if b0 <= b < b1:
                add(drums, at(b), clap(), 0.55, 0.05)
        for k in range(8):
            b = cb + k * 0.5
            if b0 <= b < b1:
                add(drums, at(b), hat(open_=(k % 2 == 1)), 0.22 if k % 2 else 0.14, 0.3 if k % 2 else -0.3)


# ---- hook (0-8): muffled stabs and squeak with a thin kick; four joins, four commands, four tired chimes ----
groove(0, 8, full=False)
for b in range(8):
    add(fx, at(b), kick(0.2, 0.6), 0.25)
H_JOIN = [0.5, 2.25, 4, 5.75]
for k, j in enumerate(H_JOIN):
    add(fx, at(j), blip(75, 82), 0.22, -0.2)
    add(fx, at(j + 0.5), pop(720), 0.42)
    add(fx, at(j + 1), chime(87 - k), 0.2, 0.2)
add(fx, at(4) + 0.05, thud(), 0.45)
add(fx, at(4.5), pluck(70, 0.4), 0.3)
add(fx, at(5), pluck(68, 0.6), 0.28)
add(fx, at(7), swell(at(1)), 0.4)

# ---- turn (8-12): sticker slap, marker strokes for "Member" ----
add(fx, at(8), slap(), 1.0)
add(music, at(8), stab(CHORDS[0], 0.6), 0.25)
strokes = [(9.0, 0.18), (9.3, 0.16), (9.55, 0.2), (9.85, 0.14), (10.05, 0.2), (10.3, 0.18)]
for b, d in strokes:
    add(fx, at(b), marker(d), 0.55, rng.uniform(-0.2, 0.2))
add(music, at(11), sub(39 + 12, at(1)), 0.4)
add(fx, at(11.5), swell(at(0.5)), 0.35)

# ---- command (12-22): full groove ----
groove(12, 22)
C_TYPE, C_SEND, C_REPLY = 12 + 1, 12 + 4, 12 + 4.75
cmd = ',autorole add @Member'
t0, t1 = at(C_TYPE), at(C_SEND) - 0.25


def inout(x):
    # the same quartic ease-in-out as the typing in index.html
    x = min(1, max(0, x))
    return 8 * x ** 4 if x < 0.5 else 1 - (-2 * x + 2) ** 4 / 2


shown = 0
for f in range(int(t0 * FPS), int(at(C_SEND) * FPS)):
    n = int(np.ceil(len(cmd) * inout((f / FPS - t0) / (t1 - t0))))
    if n > shown and cmd[n - 1] != ' ':
        add(fx, f / FPS, tick(), 0.3, rng.uniform(-0.3, 0.3))
    shown = max(shown, n)
add(fx, at(C_SEND), pop(780), 0.5)
add(fx, at(C_REPLY), chime(82), 0.26)
add(fx, at(C_REPLY + 0.25), chime(87), 0.24)
add(fx, at(C_REPLY + 0.5), chime(94), 0.2)
for k, (ob, idx) in enumerate(((6, 3), (6.5, 4), (7, 5), (7.5, 4), (8, 6), (9, 4))):
    add(music, at(12 + ob), pluck(PENTA[idx], 0.35), 0.22, -0.2 + 0.08 * k)

# ---- result (22-31) ----
groove(22, 31)
add(fx, at(22 + 1), blip(75, 82), 0.3, -0.2)
add(fx, at(22 + 1.5), pop(1100), 0.38)
add(fx, at(22 + 1.52), sparkle(87), 0.16)
for k, (ob, idx) in enumerate(((4, 2), (4.5, 3), (5, 4), (6, 5), (6.5, 4), (7, 6), (8, 5))):
    add(music, at(22 + ob), pluck(PENTA[idx], 0.35), 0.22, 0.2 - 0.06 * k)

# ---- fact (31-38) ----
groove(31, 38)
add(fx, at(31 + 1.5), pop(760), 0.45)
add(fx, at(31 + 2.25), buzz(39, 0.18), 0.4)
add(fx, at(31 + 2.25) + 0.21, buzz(38, 0.3), 0.4)

# ---- end card (38-46): stab chord on the logo, lead flourish, rolled Ebm(add9) ----
groove(38, 44)
add(fx, at(38), stab((63, 66, 70, 75), 0.5), 0.3)
for k, (ob, idx) in enumerate(((1, 0), (1.5, 1), (2, 2), (2.5, 3), (3, 4), (3.5, 5), (4, 6), (5, 4))):
    add(music, at(38 + ob), pluck(PENTA[idx] + 12 if idx < 3 else PENTA[idx], 0.4), 0.22, -0.3 + 0.08 * k)
end_len = DUR - at(44) + 0.05
for k, m in enumerate((51, 58, 63, 65, 66, 70)):
    t = tt(end_len - k * 0.04)
    g = pluck(m + 12, len(t) / SR) * 0.4 + np.sin(2 * np.pi * midi(m) * t) * np.exp(-t / 1.3) * 0.6
    add(fx, at(44) + k * 0.04, g, 0.13)
add(music, at(44), sub(39 + 12, end_len), 0.45)
add(drums, at(44), kick(), 0.8)

# hook muffle: low-pass the music bed before the turn
cut = int(at(8) * SR)
for ch in range(2):
    music[:cut, ch] = lp(music[:cut, ch], 650, 4)

mix = music * 0.9 + drums * 0.8 + fx
mix = np.tanh(mix * 1.1) / 1.1
mix /= np.max(np.abs(mix)) / 0.89

out = sys.argv[1] if len(sys.argv) > 1 else 'sound.wav'
with wave.open(out, 'wb') as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((mix * 32767).astype('<i2').tobytes())
print(out, f'{DUR:.3f}s')
