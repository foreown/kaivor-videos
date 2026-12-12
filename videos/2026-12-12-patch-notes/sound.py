#!/usr/bin/env python3
"""Original sound for the patch-notes video (all synthesised, no samples, no music licence needed).

Usage: python3 sound.py out.wav
Then:  python3 tools/finish_audio.py silent.mp4 out.wav final.mp4

116.13 BPM (31 video frames a beat) Bb-major northern soul (Bb - Gm - Eb - F, one bar each): the "Motown beat"
(snare and clap on every beat, a four-on-the-floor kick, tambourine on the eighths), a bright upright piano
pounding quarter-note chords, a busy melodic bass, a vibraphone for the pings and a synthesised horn section
(trumpets and a baritone sax) for the stabs and the end-card riff.
Shots in beats, as in index.html: hook 0-7, turn 7-10, action 10-17, result 17-26, fact 26-32, end 32-39 (20.15 s).

- hook: only bass, kick and a tambourine, low-passed and quiet, like a record across the room; a message pop for
  sol's line already there, three pops for teo's questions with a rising two-note vibe "?" each, and a sagging
  baritone-sax "bwahh" on "What did he miss?".
- turn: the band stops; a dot-matrix printer screeches line by line in nine steps as the printout feeds up, its
  carriage clacking at each line, then a snare-and-tom fill into the action.
- action: the full band comes in; key ticks while mira types, a send pop, a two-note vibe chime for Kaivor's reply.
- result: a full horn stab when the patch notes land, and three rising vibe pings for the three marked lines.
- fact: a horn hit on the cut, a short printer zip for each of the seven section names, a vibe ping for the last line.
- end: a trumpet riff over the groove, ending on a held Bb6/9 with a piano roll and the vibes, ringing out.
"""
import sys, wave
import numpy as np
from scipy.signal import butter, sosfilt

SR = 48000
FPS = 60
BEAT = 31 / FPS
TOTAL_BEATS = 39
DUR = TOTAL_BEATS * BEAT
N = int(round(SR * DUR))
rng = np.random.default_rng(1212)

HOOK, TURN, ACTION, RESULT, FACT, END = 0, 7, 10, 17, 26, 32
L = np.zeros(N); R = np.zeros(N)
ML = np.zeros(N); MR = np.zeros(N)   # the hook bus, muffled at the end


def midi(n):
    return 440.0 * 2 ** ((n - 69) / 12)


def tt(d):
    return np.arange(int(d * SR)) / SR


def lp(x, f, order=2):
    return sosfilt(butter(order, f, 'low', fs=SR, output='sos'), x)


def hp(x, f, order=2):
    return sosfilt(butter(order, f, 'high', fs=SR, output='sos'), x)


def bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], 'band', fs=SR, output='sos'), x)


def bt(b):
    return b * BEAT


def add(sig, t0, gain=1.0, pan=0.0, bus='main'):
    i = int(round(t0 * SR))
    if i >= N:
        return
    if i < 0:
        sig = sig[-i:]; i = 0
    sig = sig[: N - i]
    lg = np.cos((pan + 1) * np.pi / 4) * gain
    rg = np.sin((pan + 1) * np.pi / 4) * gain
    a, b = (L, R) if bus == 'main' else (ML, MR)
    a[i:i + len(sig)] += sig * lg
    b[i:i + len(sig)] += sig * rg


# ---------------------------------------------------------------- instruments
def kick(vel=1.0):
    t = tt(0.32)
    f = 48 + 90 * np.exp(-t * 28)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return (np.sin(ph) * np.exp(-t * 9) + 0.25 * np.exp(-t * 300) * rng.standard_normal(len(t))) * vel


def snare(vel=1.0):
    t = tt(0.22)
    noise = bp(rng.standard_normal(len(t)), 1500, 8000) * np.exp(-t * 18)
    tone = np.sin(2 * np.pi * 190 * t) * np.exp(-t * 30)
    return (0.8 * noise + 0.5 * tone) * vel


def clap(vel=1.0):
    t = tt(0.18)
    n = bp(rng.standard_normal(len(t)), 900, 3500)
    env = np.zeros_like(t)
    for k, d in enumerate((0.0, 0.009, 0.018)):
        env += np.where(t >= d, np.exp(-(t - d) * (160 if k < 2 else 26)), 0)
    return n * env * 0.6 * vel


def tamb(vel=1.0, long=False):
    t = tt(0.16 if long else 0.08)
    n = hp(rng.standard_normal(len(t)), 7000, 4)
    jing = sum(np.sin(2 * np.pi * f * t) for f in (6100, 7350, 8900)) * 0.15
    return (n + jing) * np.exp(-t * (24 if long else 55)) * vel


def tom(note, vel=1.0):
    t = tt(0.3)
    f = midi(note) * (1 + 0.4 * np.exp(-t * 30))
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 11) * vel


def piano(notes, d=0.32, vel=1.0):
    t = tt(d + 0.3)
    s = np.zeros_like(t)
    for n in notes:
        f = midi(n) * (1 + 0.0012 * rng.standard_normal())   # a slightly honky upright
        for h, a in ((1, 1.0), (2, 0.55), (3, 0.3), (4, 0.18), (5, 0.1), (6, 0.06)):
            s += a * np.sin(2 * np.pi * f * h * t) * np.exp(-t * (3 + 2.2 * h))
    s += 0.2 * hp(rng.standard_normal(len(t)), 2500) * np.exp(-t * 250)   # hammer
    env = np.clip(t / 0.002, 0, 1) * np.clip((d + 0.3 - t) / 0.3, 0, 1) * np.where(t < d, 1, np.exp(-(t - d) * 14))
    return s * env * vel / len(notes)


def bass(note, d, vel=1.0):
    t = tt(d)
    f = midi(note)
    s = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * 2 * f * t) + 0.12 * np.sin(2 * np.pi * 3 * f * t)
    env = np.clip(t / 0.004, 0, 1) * np.exp(-t * 3.2) * np.clip((d - t) / 0.03, 0, 1)
    return lp(s * env, 1400) * vel


def vibe(note, d=1.2, vel=1.0):
    t = tt(d)
    f = midi(note)
    trem = 1 + 0.25 * np.sin(2 * np.pi * 5.5 * t)
    s = np.sin(2 * np.pi * f * t) * np.exp(-t * 2.2) + 0.25 * np.sin(2 * np.pi * 4 * f * t) * np.exp(-t * 9)
    return s * trem * np.clip(t / 0.002, 0, 1) * vel


def saw(f, t, detune=0.0):
    ph = (f * (1 + detune) * t) % 1.0
    return 2 * ph - 1


def horn(notes, d, vel=1.0, bright=2600):
    t = tt(d + 0.08)
    s = np.zeros_like(t)
    vib = 1 + 0.004 * np.sin(2 * np.pi * 5.2 * t) * np.clip((t - 0.15) / 0.2, 0, 1)
    for n in notes:
        f = midi(n) * vib
        for dt in (-0.004, 0.0, 0.005):
            s += saw(f, t, dt)
    env = np.clip(t / 0.03, 0, 1) * np.clip((d + 0.08 - t) / 0.08, 0, 1)
    cutoff_env = 0.4 + 0.6 * np.clip(t / 0.06, 0, 1)
    out = lp(s * env * cutoff_env, bright, 2)
    return out * vel / (3 * len(notes))


def bari(n0, n1, d, vel=1.0):
    """A baritone sax note bending from n0 down to n1."""
    t = tt(d)
    bend = n0 + (n1 - n0) * np.clip((t - 0.1) / (d * 0.8), 0, 1) ** 1.5
    f = 440 * 2 ** ((bend - 69) / 12) * (1 + 0.006 * np.sin(2 * np.pi * 5 * t))
    ph = np.cumsum(f) / SR
    s = 2 * (ph % 1) - 1
    s = lp(s, 1100, 2) + 0.06 * bp(rng.standard_normal(len(t)), 1500, 4000)
    env = np.clip(t / 0.05, 0, 1) * np.clip((d - t) / 0.12, 0, 1)
    return s * env * vel


def pop(f0=880, vel=1.0):
    t = tt(0.09)
    f = f0 * (1.6 - 0.6 * np.clip(t / 0.03, 0, 1))
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 45) * vel


def tick(vel=1.0):
    t = tt(0.025)
    return bp(rng.standard_normal(len(t)), 2000, 6000) * np.exp(-t * 300) * vel


def printer_line(d, vel=1.0, pitch=1.0):
    """A dot-matrix print line: a buzzy needle head (pins firing ~ 60 times a second against a 1.1 kHz whine)."""
    t = tt(d)
    whine = np.sign(np.sin(2 * np.pi * 1100 * pitch * t)) * 0.3
    pins = (np.sin(2 * np.pi * 62 * t) > 0.2).astype(float)
    grit = bp(rng.standard_normal(len(t)), 1800 * pitch, 6000)
    s = (whine + grit) * (0.35 + 0.65 * pins)
    env = np.clip(t / 0.005, 0, 1) * np.clip((d - t) / 0.01, 0, 1)
    return bp(s * env, 600, 7000) * vel


def clack(vel=1.0):
    t = tt(0.06)
    return (bp(rng.standard_normal(len(t)), 400, 2500) * np.exp(-t * 90) + 0.4 * np.sin(2 * np.pi * 180 * t) * np.exp(-t * 60)) * vel


# ---------------------------------------------------------------- harmony
# Bb - Gm - Eb - F, one bar (4 beats) each, from beat 0.
CHORDS = [
    (46, [58, 62, 65, 70]),   # Bb
    (43, [58, 62, 67, 70]),   # Gm
    (39, [58, 63, 67, 70]),   # Eb
    (41, [57, 60, 65, 69]),   # F
]


def chord_at(beat):
    return CHORDS[int(beat // 4) % 4]


def groove(b0, b1, bus='main', full=True, gain=1.0):
    for b in range(b0, b1):
        root, ch = chord_at(b)
        t0 = bt(b)
        add(kick(0.9), t0, 0.9 * gain, 0, bus)
        if full:
            add(snare(0.55), t0, 0.5 * gain, 0.05, bus)
            add(clap(0.8), t0 + 0.004, 0.45 * gain, -0.1, bus)
            add(piano(ch, BEAT * 0.55, 1.0), t0, 0.55 * gain, -0.15, bus)
        for e in (0, 0.5):
            add(tamb(0.7 if e else 0.45, long=bool(e)), t0 + bt(e), 0.3 * gain, 0.45, bus)
        # a busy Motown bass: root on the beat, a pickup on the "and"
        pos = b % 4
        line = {0: (root, root + 12), 1: (root + 7, root + 5), 2: (root + 12, root + 7), 3: (root + 4, root + 2)}[pos]
        add(bass(line[0], bt(0.5)), t0, 0.7 * gain, 0, bus)
        add(bass(line[1], bt(0.45), 0.7), t0 + bt(0.5), 0.6 * gain, 0, bus)


# ---------------------------------------------------------------- hook (0-7): a record across the room
groove(HOOK, TURN, bus='muff', full=False, gain=0.8)
add(pop(800), bt(0) + 0.02, 0.18, -0.2)
for q in (0.75, 2.0, 3.25):
    add(pop(900), bt(q), 0.28, 0.2)
    add(vibe(74, 0.5), bt(q) + 0.08, 0.16, 0.25)
    add(vibe(79 if q < 3 else 81, 0.7), bt(q) + 0.24, 0.16, 0.25)
add(bari(53, 46, bt(1.9), 1.0), bt(4.75), 0.35, 0)
add(kick(1.0), bt(4.75), 0.6)

# ---------------------------------------------------------------- turn (7-10): the printer
t_feed = bt(TURN) + 0.12
step = 1.25 / 9
for k in range(9):
    add(printer_line(step * 0.62, 1.0, 1.0 + 0.04 * (k % 3)), t_feed + k * step, 0.4, 0.3 - 0.07 * k)
    add(clack(), t_feed + k * step + step * 0.66, 0.35, 0)
add(bass(46, bt(1.0)), bt(TURN), 0.6)
for i, (b, n) in enumerate(((9.0, 50), (9.25, 47), (9.5, 45), (9.75, 43))):
    add(tom(n, 0.9), bt(b), 0.5, -0.3 + 0.2 * i)
add(snare(1.0), bt(9.75), 0.35)

# ---------------------------------------------------------------- action (10-17): full band, mira types
groove(ACTION, TOTAL_BEATS - 3)
ty0, ty1 = ACTION + 0.4, ACTION + 2.4
for k in range(30):
    add(tick(0.9), bt(ty0) + (bt(ty1) - bt(ty0)) * k / 30 + rng.uniform(0, 0.01), 0.2, rng.uniform(-0.2, 0.2))
add(pop(1000), bt(ACTION + 2.6), 0.35, 0.1)
add(vibe(77, 1.0), bt(ACTION + 3.6), 0.35, -0.1)
add(vibe(82, 1.2), bt(ACTION + 3.85), 0.35, 0.1)

# ---------------------------------------------------------------- result (17-26): the patch notes land
add(horn([70, 74, 77], bt(0.6), 1.0), bt(RESULT + 0.2), 0.5)
add(horn([58, 62], bt(0.6), 1.0, 1400), bt(RESULT + 0.2), 0.35)
for k, n in enumerate((74, 77, 82)):
    add(vibe(n, 1.0), bt(RESULT + 2.2 + 1.2 * k), 0.4, -0.2 + 0.2 * k)

# ---------------------------------------------------------------- fact (26-32): seven section names print
add(horn([67, 70, 74], bt(0.5), 1.0), bt(FACT), 0.45)
for k in range(7):
    add(printer_line(0.16, 1.0, 1.1), bt(FACT) + 0.1 + k * bt(0.5), 0.1, 0.15)
add(vibe(82, 1.2), bt(FACT + 4.6), 0.35)

# ---------------------------------------------------------------- end (32-39): riff and a held Bb6/9
riff = [(0.0, 70, 0.4), (0.5, 72, 0.4), (1.0, 74, 0.9), (2.0, 77, 0.4), (2.5, 74, 0.4), (3.0, 77, 0.4), (3.5, 79, 0.4)]
for b, n, d in riff:
    add(horn([n, n - 12], bt(d), 0.9), bt(END + b), 0.38)
add(horn([70, 74, 79, 84], bt(2.8), 1.0), bt(TOTAL_BEATS - 3), 0.7)
for k, n in enumerate((46, 53, 58, 62, 67, 72)):
    add(piano([n], bt(2.5), 0.9), bt(TOTAL_BEATS - 3) + k * 0.025, 0.5, -0.3 + 0.1 * k)
add(bass(34, bt(2.8)), bt(TOTAL_BEATS - 3), 0.7)
add(kick(1.0), bt(TOTAL_BEATS - 3), 0.8)
add(clap(1.0), bt(TOTAL_BEATS - 3), 0.5)
add(vibe(86, 2.0), bt(TOTAL_BEATS - 2.5), 0.3)

# ---------------------------------------------------------------- mix
ML[:] = lp(ML, 650, 4) * 0.95
MR[:] = lp(MR, 650, 4) * 0.95
L += ML; R += MR
# tiny room
for buf in (L, R):
    d = int(0.023 * SR)
    buf[d:] += 0.12 * buf[:-d]
fade = int(0.03 * SR)
for buf in (L, R):
    buf[-fade:] *= np.linspace(1, 0, fade)
peak = max(np.abs(L).max(), np.abs(R).max())
st = np.stack([L, R], axis=1) / peak * 0.85
out = (st * 32767).astype(np.int16)
with wave.open(sys.argv[1], 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes(out.tobytes())
print(f'{sys.argv[1]}: {DUR:.3f} s')
