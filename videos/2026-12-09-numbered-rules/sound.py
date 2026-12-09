#!/usr/bin/env python3
"""Original sound for the numbered-rules video (all synthesised, no samples, no music licence needed).

Usage: python3 sound.py out.wav
Then:  python3 tools/finish_audio.py silent.mp4 out.wav final.mp4

120 BPM (30 video frames a beat) G-minor tango (Gm - D7 - Gm - Cm6 | Gm - Eb7 - D7 - Gm, one bar each): a
staccato "marcato en cuatro" piano on every beat with the first and third accented, a plucked double bass on 1 and
3 with a walk-up on 4, a reedy bandoneon (detuned pulse waves through a bellows envelope and a nasal band-pass)
playing the melody, a bowed-string pad that swells into the downbeats, and in the fact shot the "3-3-2" syncopa.
Shots in beats, as in index.html: hook 0-6, turn 6-9, action 9-16, cite 16-22, result 22-29, fact 29-35,
end 35-41 (20.5 s).

- hook: just the bass and a lone, muffled bandoneon (no piano yet); a soft DM ding when the warning arrives,
  two message pops for juno and a sagging two-note bandoneon "huh?".
- turn: a full tango stab on the downbeat, then three pencil ticks with rising piano notes for "1. 2. 3.".
- action: the marcato groove enters; key ticks while teo types, a send pop, a two-note chime for Kaivor's reply.
- cite: key ticks for the command, a bright ping when "r3" is marked, a quick swish for the arrow and a big
  accented stab with a bass drop for "Rule 3 (No spam)", a chime for "Warned juno".
- result: a softer DM ding for the new notice, the groove a little quieter, two message pops and a warm
  resolving bandoneon phrase for "ok fair".
- fact: the piano switches to the 3-3-2 syncopa; one chime for the line and three climbing chimes for the rows.
- end: the bandoneon takes the tune over a string swell, then the classic tango ending: two stabs, D7 then Gm,
  that ring out to the end.
"""
import sys, wave
import numpy as np
from scipy.signal import butter, sosfilt

SR = 48000
FPS = 60
BEAT = 30 / FPS
TOTAL_BEATS = 41
DUR = TOTAL_BEATS * BEAT
N = int(round(SR * DUR))
rng = np.random.default_rng(1209)

HOOK, TURN, ACTION, CITE, RESULT, FACT, END = 0, 6, 9, 16, 22, 29, 35
L = np.zeros(N)
R = np.zeros(N)


def bt(b):
    return b * BEAT


def midi(n):
    return 440.0 * 2 ** ((n - 69) / 12)


def add(sig, t0, gain=1.0, pan=0.0):
    i = int(round(t0 * SR))
    if i >= N:
        return
    if i < 0:
        sig = sig[-i:]
        i = 0
    sig = sig[: N - i]
    lg = np.cos((pan + 1) * np.pi / 4) * gain
    rg = np.sin((pan + 1) * np.pi / 4) * gain
    L[i:i + len(sig)] += sig * lg
    R[i:i + len(sig)] += sig * rg


def tt(d):
    return np.arange(int(d * SR)) / SR


def lp(x, f, order=2):
    return sosfilt(butter(order, f, 'low', fs=SR, output='sos'), x)


def hp(x, f, order=2):
    return sosfilt(butter(order, f, 'high', fs=SR, output='sos'), x)


def bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], 'band', fs=SR, output='sos'), x)


# ---------------------------------------------------------------- instruments
def piano(notes, d=0.22, vel=1.0):
    """Staccato piano chord: additive partials with a hammer click and a fast damped decay."""
    t = tt(d + 0.12)
    out = np.zeros_like(t)
    for n in notes:
        f = midi(n)
        env = np.exp(-t * 9) * np.clip((d + 0.02 - t) / 0.06, 0, 1) ** 2
        for k, a in enumerate([1, 0.5, 0.28, 0.15, 0.08], start=1):
            out += a * np.sin(2 * np.pi * f * k * t * (1 + 0.0004 * k * k)) * env * np.exp(-t * k * 2)
    click = rng.standard_normal(len(t)) * np.exp(-t * 600) * 0.15
    return (out / max(1, len(notes)) + hp(click, 2000)) * vel


def bass(n, d=0.42, vel=1.0):
    """Plucked double bass: a low sine with a woody body and a quick thump."""
    t = tt(d + 0.1)
    f = midi(n)
    env = np.exp(-t * 5) * np.clip((d + 0.05 - t) / 0.08, 0, 1)
    s = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t * 9) + 0.12 * np.sin(2 * np.pi * 3 * f * t) * np.exp(-t * 14)
    thump = np.sin(2 * np.pi * 60 * t) * np.exp(-t * 40) * 0.4
    return (s * env + thump) * 0.8 * vel


def pulse(f, t, width):
    ph = (f * t) % 1.0
    return np.where(ph < width, 1.0, -1.0) - (2 * width - 1)


def bandoneon(n, d, vel=1.0, muffle=None, bend=0.0):
    """Reedy bandoneon: two detuned pulse waves plus an octave, a bellows swell, a nasal band-pass."""
    t = tt(d + 0.15)
    f = midi(n) * (1 + bend * np.clip(t / max(d, 1e-3), 0, 1))
    ph1 = np.cumsum(f * 1.003) / SR
    ph2 = np.cumsum(f * 0.997) / SR
    s = (np.where(ph1 % 1 < 0.38, 1.0, -1.0) + np.where(ph2 % 1 < 0.42, 1.0, -1.0) + 0.4 * np.where((2 * ph1) % 1 < 0.5, 1.0, -1.0)) / 2.4
    att = np.clip(t / 0.05, 0, 1)
    rel = np.clip((d + 0.12 - t) / 0.12, 0, 1)
    swell = 0.8 + 0.2 * np.sin(2 * np.pi * 5.2 * t) * np.clip(t / 0.3, 0, 1)   # bellows tremor
    s = s * att * rel * swell
    s = bp(s, 300, 3200) + 0.6 * bp(s, 900, 1500)
    if muffle:
        s = lp(s, muffle, 4)
    return s * 0.32 * vel


def strings(notes, d, vel=1.0):
    """Bowed string pad: detuned saws, slow attack, low-passed."""
    t = tt(d)
    out = np.zeros_like(t)
    for n in notes:
        for det in (-0.004, 0.0, 0.005):
            f = midi(n) * (1 + det)
            out += 2 * ((f * t) % 1.0) - 1
    out /= 3 * max(1, len(notes))
    env = np.clip(t / (d * 0.6), 0, 1) ** 2 * np.clip((d - t) / 0.08, 0, 1)
    return lp(out, 2400, 2) * env * 0.5 * vel


def chime(notes, d=0.7, vel=1.0, gap=0.06):
    out = np.zeros(int((d + gap * len(notes) + 0.1) * SR))
    for j, n in enumerate(notes):
        t = tt(d)
        f = midi(n)
        s = (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * 2.76 * f * t) * np.exp(-t * 8)) * np.exp(-t * 5)
        i = int(j * gap * SR)
        out[i:i + len(s)] += s
    return out * 0.35 * vel


def tick(vel=1.0):
    t = tt(0.03)
    return hp(rng.standard_normal(len(t)), 3000) * np.exp(-t * 260) * 0.25 * vel


def pop(vel=1.0, f0=900):
    t = tt(0.09)
    f = f0 * np.exp(-t * 18)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 45) * 0.45 * vel


def pencil(vel=1.0):
    t = tt(0.12)
    s = bp(rng.standard_normal(len(t)), 2500, 7000) * np.exp(-t * 30) * (1 + 0.6 * np.sin(2 * np.pi * 70 * t))
    return s * 0.3 * vel


def swish(d=0.25, vel=1.0):
    t = tt(d)
    noise = rng.standard_normal(len(t))
    env = np.sin(np.pi * t / d) ** 2
    lo = bp(noise, 600, 1600) * np.clip(1 - t / d, 0, 1)
    hi = bp(noise, 2500, 6000) * np.clip(t / d, 0, 1)
    return (lo + hi) * env * 0.25 * vel


# ---------------------------------------------------------------- harmony
# bar = 4 beats; chords per bar (piano voicing, bass root)
G = 55  # G3
CH = {
    'Gm': ([62, 67, 70], 43), 'D7': ([62, 66, 69, 72], 38), 'Cm6': ([60, 63, 67, 69], 36),
    'Eb7': ([63, 67, 70, 73], 39),
}
BARS = ['Gm', 'D7', 'Gm', 'Cm6', 'Gm', 'Eb7', 'D7', 'Gm', 'Cm6', 'D7', 'Gm']


def chord_at(beat):
    return BARS[min(int(beat // 4), len(BARS) - 1)]


# ---------------------------------------------------------------- groove
def groove(b0, b1, vel=1.0, syncopa=False):
    b = b0
    while b < b1 - 1e-6:
        name = chord_at(b)
        notes, root = CH[name]
        pos = b % 4
        acc = 1.0 if pos in (0, 2) else 0.62
        if not syncopa:
            add(piano(notes, 0.2, acc * vel), bt(b), 0.9, -0.15)
        add(bass(root if pos in (0, 2) else (root + 7 if pos == 1 else root + (2 if pos == 3 else 0)), 0.4, (1.0 if pos in (0, 2) else 0.55) * vel), bt(b), 0.95, 0.05)
        if pos == 3:  # walk-up eighth before the next bar
            nxt = CH[chord_at(b + 1)][1]
            add(bass(nxt - 1, 0.2, 0.5 * vel), bt(b + 0.5), 0.8, 0.05)
        b += 1
    if syncopa:  # 3-3-2: piano on beats 1, the "and" of 2, and 4 of each bar
        bar0 = int(b0 // 4) * 4
        for bar in range(bar0, int(np.ceil(b1)), 4):
            for off in (0, 1.5, 3):
                bb = bar + off
                if b0 - 1e-6 <= bb < b1:
                    add(piano(CH[chord_at(bb)][0], 0.24, (1.0 if off == 0 else 0.8) * vel), bt(bb), 0.95, -0.15)


# melody (beat, midi, length in beats, vel)
MELODY = [
    # action: the tune enters
    (9.0, 74, 0.5, 0.9), (9.5, 72, 0.5, 0.8), (10.0, 70, 1.0, 0.9), (11.0, 69, 0.5, 0.8), (11.5, 70, 0.5, 0.8),
    (12.0, 72, 1.5, 0.9), (13.5, 70, 0.5, 0.7), (14.0, 69, 0.5, 0.8), (14.5, 67, 0.5, 0.7), (15.0, 66, 1.0, 0.9),
    # cite
    (16.0, 67, 0.75, 0.8), (16.75, 70, 0.25, 0.7), (17.0, 74, 1.0, 0.9), (18.5, 75, 0.5, 0.8), (19.0, 74, 0.5, 0.8),
    (19.5, 72, 0.5, 0.7), (20.0, 70, 1.0, 0.9), (21.0, 69, 1.0, 0.8),
    # result (softer)
    (22.5, 70, 0.5, 0.55), (23.0, 72, 0.5, 0.55), (23.5, 70, 0.5, 0.5), (24.0, 69, 1.5, 0.55),
    (26.0, 67, 0.5, 0.5), (26.5, 69, 0.5, 0.5), (27.0, 70, 1.0, 0.6), (28.0, 74, 1.0, 0.7),
    # end: the tune over the string swell
    (35.0, 74, 0.5, 0.9), (35.5, 75, 0.5, 0.85), (36.0, 74, 0.5, 0.85), (36.5, 72, 0.5, 0.8), (37.0, 70, 1.0, 0.9),
    (38.0, 69, 1.0, 0.85),
]

# ---------------------------------------------------------------- hook (0-6)
for b in range(0, 6):
    notes, root = CH[chord_at(b)]
    add(bass(root if b % 2 == 0 else root + 7, 0.4, 0.75 if b % 2 == 0 else 0.45), bt(b), 0.9, 0.05)
add(bandoneon(67, 1.9, 0.7, muffle=1100), bt(0.0), 0.9, 0.2)
add(bandoneon(66, 0.9, 0.6, muffle=1100), bt(4.0), 0.9, 0.2)
add(chime([79, 74], 0.6, 0.7, 0.08), 0.25, 0.8, 0.1)            # DM ding: the warning arrives
add(pop(0.8, 950), 1.5, 0.9, -0.1)                               # know WHAT??
add(pop(0.7, 1050), 2.0, 0.9, -0.1)                              # which rule
add(bandoneon(70, 0.22, 0.7, bend=0.0), 2.2, 0.85, 0.15)         # huh?
add(bandoneon(69, 0.45, 0.6, bend=-0.03), 2.45, 0.85, 0.15)

# ---------------------------------------------------------------- turn (6-9)
add(piano(CH['D7'][0] + [50], 0.35, 1.2), bt(TURN), 1.0, 0.0)
add(bass(38, 0.5, 1.1), bt(TURN), 1.0, 0.0)
add(strings([62, 66, 69], bt(1.0), 0.5), bt(TURN), 0.8, 0.0)
for i, n in enumerate([67, 70, 74]):
    t0 = bt(TURN) + 0.35 + i * 0.16
    add(pencil(1.0), t0, 0.8, -0.2 + 0.2 * i)
    add(piano([n + 12], 0.2, 0.7), t0, 0.8, -0.2 + 0.2 * i)
add(bass(38, 0.3, 0.6), bt(TURN + 2.5), 0.8, 0.0)

# ---------------------------------------------------------------- groove sections
groove(ACTION, CITE, 1.0)
groove(CITE, RESULT, 1.0)
groove(RESULT, FACT, 0.7)
groove(FACT, END, 0.95, syncopa=True)
groove(END, 39, 0.9)
for (b, n, ln, v) in MELODY:
    add(bandoneon(n, bt(ln) * 0.92, v), bt(b), 0.9, 0.2)
add(strings([62, 67, 70], bt(4), 0.5), bt(ACTION), 0.7, -0.1)
add(strings([62, 66, 69, 72], bt(3), 0.45), bt(ACTION + 4), 0.7, -0.1)
add(strings([62, 67, 70], bt(4), 0.4), bt(RESULT), 0.6, -0.1)
add(strings([62, 66, 69, 72], bt(4), 0.7), bt(END), 0.8, -0.1)

# ---------------------------------------------------------------- action sfx
a0 = bt(ACTION)
for k in range(22):
    add(tick(0.8 + 0.4 * rng.random()), a0 + 0.4 + k * (1.35 / 22), 0.8, rng.uniform(-0.3, 0.3))
add(pop(0.9), a0 + 1.85, 0.9, 0.0)
add(chime([79, 86], 0.6, 0.8, 0.07), a0 + 2.3, 0.8, 0.1)

# ---------------------------------------------------------------- cite sfx
c0 = bt(CITE)
for k in range(14):
    add(tick(0.8 + 0.4 * rng.random()), c0 + 0.2 + k * (0.75 / 14), 0.8, rng.uniform(-0.3, 0.3))
add(chime([91], 0.4, 0.8), c0 + 1.0, 0.8, 0.0)                    # r3 marked
add(swish(0.2, 0.9), c0 + 1.12, 0.9, 0.0)                         # arrow
add(piano(CH['Gm'][0] + [55, 74], 0.45, 1.5), c0 + 1.3, 1.0, 0.0)  # Rule 3 (No spam)
add(bass(31, 0.6, 1.3), c0 + 1.3, 1.0, 0.0)
add(chime([79, 86], 0.6, 0.8, 0.07), c0 + 2.0, 0.8, 0.1)          # Warned juno

# ---------------------------------------------------------------- result sfx
r0 = bt(RESULT)
add(chime([79, 74], 0.6, 0.6, 0.08), r0 + 0.25, 0.8, 0.1)
add(pop(0.8, 950), r0 + 1.9, 0.9, -0.1)
add(pop(0.7, 1050), r0 + 2.4, 0.9, -0.1)

# ---------------------------------------------------------------- fact sfx
f0 = bt(FACT)
add(chime([74], 0.5, 0.6), f0 + 0.5, 0.8, 0.0)
for i, n in enumerate([79, 83, 86]):
    add(chime([n], 0.5, 0.7), f0 + 1.0 + i * 0.5, 0.8, -0.2 + 0.2 * i)

# ---------------------------------------------------------------- end: chan-chan
e0 = bt(END)
add(piano(CH['D7'][0] + [50], 0.18, 1.3), bt(39.0), 1.0, 0.0)
add(bass(38, 0.25, 1.2), bt(39.0), 1.0, 0.0)
t = tt(bt(1.5))
final = piano([55, 62, 67, 70, 74], 0.9, 1.4)
add(final, bt(40.0) - 0.25, 1.0, 0.0)
add(bass(31, 0.9, 1.3), bt(40.0) - 0.25, 1.0, 0.0)
add(bandoneon(67, 0.95, 0.8), bt(40.0) - 0.25, 0.8, 0.2)
add(strings([55, 62, 70], 1.2, 0.5), bt(40.0) - 0.25, 0.7, -0.1)

# ---------------------------------------------------------------- mix out
mix = np.stack([L, R], axis=1)
# short room: two early reflections
for dly, g in ((0.023, 0.18), (0.041, 0.12)):
    i = int(dly * SR)
    mix[i:, 0] += mix[:-i, 1] * g
    mix[i:, 1] += mix[:-i, 0] * g
fade = np.ones(N)
fn = int(0.35 * SR)
fade[-fn:] = np.linspace(1, 0, fn) ** 1.5
mix *= fade[:, None]
mix /= np.max(np.abs(mix)) * 1.12
out = sys.argv[1] if len(sys.argv) > 1 else 'sound.wav'
with wave.open(out, 'wb') as wv:
    wv.setnchannels(2)
    wv.setsampwidth(2)
    wv.setframerate(SR)
    wv.writeframes((mix * 32767).astype('<i2').tobytes())
print(out, f'{N / SR:.3f}s')
