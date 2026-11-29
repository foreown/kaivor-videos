#!/usr/bin/env python3
"""Original sound for the VoiceMaster video (all synthesised, no samples, no music licence needed).

Usage: python3 sound.py out.wav
Then:  python3 tools/finish_audio.py silent.mp4 out.wav final.mp4

A half-time 72 BPM one-drop dub on a 144 BPM grid (25 video frames a grid beat; a bar is 8 grid beats):
a rimshot and kick together on the third half-time beat, ticking hats, an off-beat organ-and-guitar skank through a
dub echo (feedback delay of 1.5 grid beats), and a round sub bass. G major in the main groove
(G - Em - C - D, half a bar each). Every shot in index.html is a whole number of grid beats, so cuts land on the
grid: hook 0-8, turn 8-11, command 11-20, result 20-32, fact 32-39, end 39-47.
The idea: a soft rising two-note blip is someone joining a voice channel, a falling one is someone leaving.
In the hook the groove plays in E minor through a wall (low-passed, "the full rooms next door"), and each of the
three joins blips and lands on a dull thunk as a channel fills. The turn has a light-switch click, a short rising
dub siren and the groove opening up into G major. The command has a key tick per typed character, a send blip and a
two-note chime for Kaivor's reply. In the result a mouse click, the join blip, and a bubbly pop as each new channel
slides in (mira's, then wren's), with a join blip for teo. The fact strips back to bass and rim, two leave blips and
a dub echo throw as the empty channel goes. The end card plays the whole groove with brass-synth stabs and rings
out on a rolled Gmaj9 with the echo tail to the final frame.
"""
import sys, wave
import numpy as np
from scipy.signal import lfilter, butter

SR = 48000
FPS = 60
BEAT_FRAMES = 25
BEAT = BEAT_FRAMES / FPS                                      # 0.41667 s grid beat
SHOT_BEATS = [8, 3, 9, 12, 7, 8]
frames = [round(b * BEAT_FRAMES) for b in SHOT_BEATS]         # same rounding as tools/capture.mjs
starts_b = np.concatenate([[0], np.cumsum(SHOT_BEATS)])
s_hook, s_turn, s_cmd, s_res, s_fact, s_end, s_total = starts_b
DUR = sum(frames) / FPS
rng = np.random.default_rng(1129)
n_all = int(SR * DUR) + 1
buses = {k: np.zeros((n_all, 2)) for k in ('wall', 'music', 'skank', 'drums', 'fx', 'echo')}


def T(beat):
    return beat * BEAT


def add(bus, at, sig, gain=1.0, pan=0.0):
    i = int(round(at * SR))
    if i >= n_all or i < 0:
        return
    sig = sig[: n_all - i] * gain
    b = buses[bus]
    b[i:i + len(sig), 0] += sig * np.sqrt((1 - pan) / 2) * 1.414
    b[i:i + len(sig), 1] += sig * np.sqrt((1 + pan) / 2) * 1.414


def tt(dur):
    return np.arange(int(dur * SR)) / SR


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def filt(x, lo=None, hi=None, order=2):
    if lo and hi:
        b, a = butter(order, [lo / (SR / 2), hi / (SR / 2)], 'band')
    elif lo:
        b, a = butter(order, lo / (SR / 2), 'high')
    else:
        b, a = butter(order, hi / (SR / 2), 'low')
    return lfilter(b, a, x, axis=0)


def env(n, a=0.005, r=0.1, hold=0.0):
    t = np.arange(n) / SR
    e = np.minimum(1, t / max(a, 1e-4))
    rel = np.where(t > a + hold, np.exp(-(t - a - hold) / max(r, 1e-4)), 1.0)
    return e * rel


# ---------------- instruments ----------------
def kick():
    t = tt(0.45)
    f = 48 + 90 * np.exp(-t / 0.03)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * env(len(t), 0.002, 0.22) * 0.95


def rim():
    t = tt(0.12)
    body = np.sin(2 * np.pi * 1650 * t) * 0.5 + np.sin(2 * np.pi * 820 * t) * 0.4
    click = filt(rng.standard_normal(len(t)), 1800, 7000) * 0.6
    return (body + click) * env(len(t), 0.0005, 0.025) * 0.7


def hat(open_=False):
    d = 0.32 if open_ else 0.06
    x = filt(rng.standard_normal(int(d * SR)), 7000, None)
    return x * env(len(x), 0.0008, 0.12 if open_ else 0.018) * 0.32


def bass(m, dur):
    t = tt(dur)
    f = hz(m)
    s = np.sin(2 * np.pi * f * t) + 0.25 * np.sin(4 * np.pi * f * t) + 0.08 * np.sin(6 * np.pi * f * t)
    return np.tanh(1.4 * s) * env(len(t), 0.012, dur * 0.6, hold=dur * 0.35) * 0.42


def organ_chop(chord, dur=0.13):
    """A short drawbar-organ stab for the skank."""
    t = tt(dur + 0.05)
    s = np.zeros(len(t))
    for m in chord:
        f = hz(m)
        for k, g in ((1, 1.0), (2, 0.5), (3, 0.3), (4, 0.18)):
            s += g * np.sin(2 * np.pi * f * k * t)
    return s / len(chord) * env(len(t), 0.003, 0.03, hold=dur * 0.6) * 0.4


def guitar_chop(chord, dur=0.1):
    """A muted guitar chank: filtered noise-excited combs, one per string."""
    n = int((dur + 0.08) * SR)
    s = np.zeros(n)
    for j, m in enumerate(chord):
        f = hz(m + 12)
        L = max(2, int(SR / f))
        exc = np.zeros(n)
        exc[j * 40:j * 40 + L] = rng.uniform(-1, 1, min(L, n - j * 40))
        b = [1.0]
        a = np.zeros(L + 2)
        a[0] = 1.0
        a[L] = -0.49
        a[L + 1] = -0.49
        s += lfilter(b, a, exc)
    s = filt(s, 500, 4500)
    return s / len(chord) * env(n, 0.001, 0.035, hold=dur * 0.4) * 0.6


def brass(chord, dur=0.32):
    t = tt(dur + 0.1)
    s = np.zeros(len(t))
    for m in chord:
        f = hz(m)
        ph = 2 * np.pi * f * t + 0.003 * np.sin(2 * np.pi * 5.5 * t)
        s += 2 * ((ph / (2 * np.pi)) % 1) - 1
    s = filt(s / len(chord), None, 2600)
    return s * env(len(t), 0.02, 0.08, hold=dur * 0.7) * 0.32


def epad(chord, dur):
    t = tt(dur)
    s = np.zeros(len(t))
    for m in chord:
        f = hz(m)
        s += np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * f * 2.003 * t)
    a = np.minimum(1, t / 0.25) * np.minimum(1, (dur - t) / 0.3)
    return s / len(chord) * np.clip(a, 0, 1) * 0.16


def blip(m0, m1, dur=0.22):
    """A soft two-note voice blip: rising for a join, falling for a leave."""
    t = tt(dur)
    half = len(t) // 2
    f = np.where(np.arange(len(t)) < half, hz(m0), hz(m1))
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = np.sin(ph) + 0.2 * np.sin(2 * ph)
    e = np.concatenate([env(half, 0.004, 0.05), env(len(t) - half, 0.004, 0.07)])
    return s * e * 0.42


def thunk():
    t = tt(0.25)
    f = 120 * np.exp(-t / 0.05) + 70
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) + filt(rng.standard_normal(len(t)), 200, 900) * 0.2
    return s * env(len(t), 0.002, 0.06) * 0.6


def switch_click():
    x = filt(rng.standard_normal(int(0.03 * SR)), 2500, 9000)
    return x * env(len(x), 0.0003, 0.005) * 0.8


def siren(dur=0.9):
    t = tt(dur)
    f = 420 * 2 ** (1.3 * np.minimum(1, t / (dur * 0.7)))
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = np.sign(np.sin(ph)) * 0.35 + np.sin(ph) * 0.65
    s = filt(s, None, 3000)
    return s * np.minimum(1, t / 0.05) * np.exp(-np.maximum(0, t - dur * 0.6) / 0.12) * 0.22


def key_tick():
    x = filt(rng.standard_normal(int(0.025 * SR)), 2000, 8000)
    return x * env(len(x), 0.0004, 0.006) * 0.35


def chime(m, dur=1.2):
    t = tt(dur)
    f = hz(m)
    s = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t / 0.15)
    return s * env(len(t), 0.002, 0.35) * 0.3


def mouse_click():
    x = filt(rng.standard_normal(int(0.02 * SR)), 1500, 6000)
    return x * env(len(x), 0.0003, 0.004) * 0.7


def pop(m=79):
    """A bubbly pop for a channel sliding in: a fast upward sine sweep."""
    t = tt(0.16)
    f = hz(m - 12) * 2 ** (np.minimum(1, t / 0.06) * 1.0)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR)
    return s * env(len(t), 0.002, 0.045) * 0.45


def poof():
    x = filt(rng.standard_normal(int(0.5 * SR)), 300, 2500)
    t = np.arange(len(x)) / SR
    return x * np.minimum(1, t / 0.08) * np.exp(-t / 0.12) * 0.35


# ---------------- groove ----------------
MINOR = [(52, [64, 67, 71]), (45, [60, 64, 69])]               # Em - Am through the wall
MAJOR = [(43, [62, 67, 71]), (40, [64, 67, 71]), (48, [64, 67, 72]), (50, [62, 66, 69])]  # G - Em - C - D


def groove(b0, b1, bus='music', chords=MAJOR, skank=True, drums=True, low=True, level=1.0, hats=True):
    """Half a bar (4 grid beats) per chord, counted from the start of the video, so it never jumps at a cut."""
    for gb in range(int(b0), int(b1)):
        ci = (gb // 4) % len(chords)
        root, chord = chords[ci]
        at = T(gb)
        inbar = gb % 8
        if drums:
            dbus = bus if bus == 'wall' else 'drums'
            if inbar == 4:
                add(dbus, at, kick(), 0.9 * level)
                add(dbus, at, rim(), 0.8 * level, -0.1)
            if hats:
                add(dbus, at, hat(open_=(inbar == 7)), 0.6 * level, 0.25)
                add(dbus, at + BEAT * 0.5, hat(), 0.35 * level, 0.25)
        if skank and gb % 2 == 1:
            sbus = bus if bus == 'wall' else 'skank'
            add(sbus, at, organ_chop(chord), 0.9 * level, -0.25)
            add(sbus, at + 0.004, guitar_chop(chord), 0.9 * level, 0.3)
        if low and gb % 4 == 0:
            # a one-drop bass figure: root (long), fifth, root up an octave
            add(bus, at + BEAT * 0.0, bass(root, BEAT * 1.6), 1.0 * level)
            add(bus, at + BEAT * 2.0, bass(root + 7, BEAT * 0.9), 0.85 * level)
            add(bus, at + BEAT * 3.0, bass(root + 12 if root < 47 else root, BEAT * 0.8), 0.75 * level)


# hook: E minor through the wall, three joins each landing on a thunk as a channel fills
groove(s_hook, s_turn, bus='wall', chords=MINOR)
for b in (1, 2, 3):
    add('fx', T(s_hook + b), blip(69, 76), 0.8, 0.0)
    add('fx', T(s_hook + b) + 0.2, thunk(), 0.7)
add('fx', T(s_hook + 5), epad([52, 59, 67], 1.2), 0.6)           # a hollow chord under the sub line

# turn: click, siren, the groove opens into G major
add('fx', T(s_turn + 1), switch_click(), 0.9)
add('fx', T(s_turn), siren(T(2.6)), 0.8)
groove(s_turn, s_cmd, skank=True, drums=False, low=True)
add('music', T(s_turn + 1), epad([55, 62, 67, 71], T(2)), 1.0)

# command: groove without the bass at first, key ticks, send, reply chime
groove(s_cmd, s_res, low=True, level=0.85)
CMD = ',voicemaster setup'
ta, ts = T(s_cmd + 0.5), T(s_cmd + 3) - 0.15


def inout(x):
    x = min(1, max(0, x))
    return 8 * x ** 4 if x < 0.5 else 1 - (-2 * x + 2) ** 4 / 2


prev = 0
for k in range(int((ts - ta) * FPS) + 1):
    shown = int(np.ceil(len(CMD) * inout(k / FPS / (ts - ta))))
    if shown > prev:
        add('fx', ta + k / FPS, key_tick(), 0.9, rng.uniform(-0.3, 0.3))
        prev = shown
add('fx', T(s_cmd + 3), blip(72, 72, 0.1), 0.5)
add('fx', T(s_cmd + 4), chime(84), 1.0, -0.15)
add('fx', T(s_cmd + 4) + 0.12, chime(91), 0.8, 0.15)

# result: full groove, click, join, pop for each new channel, teo joins
groove(s_res, s_fact)
add('fx', T(s_res + 2), mouse_click(), 1.0)
add('fx', T(s_res + 2.25), blip(69, 76), 0.8)
add('fx', T(s_res + 3), pop(79), 1.0, -0.1)
add('fx', T(s_res + 5), blip(71, 78), 0.8, 0.1)
add('fx', T(s_res + 7), blip(69, 76), 0.8, -0.1)
add('fx', T(s_res + 8), pop(83), 1.0, 0.1)
add('music', T(s_res + 9), epad([55, 62, 66, 71], T(3)), 0.8)

# fact: bass and rim only, two leave blips, a dub echo throw as the channel goes
groove(s_fact, s_end, skank=False, hats=False)
add('fx', T(s_fact + 1.5), blip(76, 69), 0.8, -0.1)
add('fx', T(s_fact + 2.5), blip(76, 69), 0.8, 0.1)
add('fx', T(s_fact + 4.25), poof(), 0.9)
add('echo', T(s_fact + 4.25), organ_chop([62, 67, 71], 0.18), 1.4)
add('echo', T(s_fact + 4.25), rim(), 0.9)

# end card: whole groove with brass stabs, then a rolled Gmaj9 ringing out
groove(s_end, s_total - 2)
for gb in range(int(s_end), int(s_total) - 2):
    if gb % 4 in (1, 3):
        root, chord = MAJOR[(gb // 4) % 4]
        add('music', T(gb) + BEAT * 0.5, brass([c + 12 for c in chord], 0.16), 0.8, 0.2 if gb % 8 < 4 else -0.2)
for j, m in enumerate([55, 62, 66, 69, 71, 74]):
    add('music', T(s_total - 2) + j * 0.03, organ_chop([m], 0.9), 0.7, -0.3 + 0.12 * j)
    add('echo', T(s_total - 2) + j * 0.03, guitar_chop([m], 0.3), 0.8, 0.3 - 0.12 * j)
add('music', T(s_total - 2), bass(43, T(2)), 1.0)
add('drums', T(s_total - 2), kick(), 0.9)
add('drums', T(s_total - 2), hat(True), 0.6)

# ---------------- mix ----------------
def echo(x, d=1.5 * BEAT, fb=0.42, n=6, lp=2400):
    y = x.copy()
    k = int(d * SR)
    tap = x
    for i in range(1, n + 1):
        tap = filt(tap, None, lp) * fb
        sh = np.zeros_like(x)
        if k * i < len(x):
            sh[k * i:] = tap[: len(x) - k * i]
        # ping-pong
        if i % 2:
            sh = sh[:, ::-1]
        y += sh
    return y


wall = filt(buses['wall'], None, 520) * 1.5
skank = buses['skank']
skank = skank + (echo(skank) - skank) * 0.55
echoed = echo(buses['echo'], fb=0.55, n=8)
mix = wall + buses['music'] + skank * 0.9 + buses['drums'] + buses['fx'] + echoed * 0.8

# fade in over 20 ms, fade out over the last 0.6 s (the sound runs to the final frame)
n = len(mix)
fade = np.ones(n)
fi = int(0.02 * SR)
fade[:fi] = np.linspace(0, 1, fi)
fo = int(0.6 * SR)
fade[-fo:] = np.linspace(1, 0.15, fo)
mix *= fade[:, None]
mix = np.tanh(mix * 0.9) / 0.9
mix /= max(1e-9, np.abs(mix).max()) / 0.85

out = (mix * 32767).astype('<i2')
with wave.open(sys.argv[1], 'wb') as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(out.tobytes())
print(f'wrote {sys.argv[1]}: {n / SR:.3f} s')
