#!/usr/bin/env python3
"""Original sound for the invite tracking video (all synthesised, no samples, no music licence needed).

Usage: python3 sound.py out.wav
Then:  python3 tools/finish_audio.py silent.mp4 out.wav final.mp4

120 BPM (30 video frames a beat) F#-minor disco (F#m9 - Bm9 - E9 - Amaj9): four-on-the-floor kick, claps on 2 and 4,
an open hat on every off-beat and a sixteenth shaker, an octave-jumping plucked bass, a Karplus-Strong
"chicken-scratch" muted guitar on sixteenths, and a detuned-saw string section for pads, stabs and runs.
Shots in beats, as in index.html: hook 0-6, turn 6-9, command 9-17, list 17-25, leaderboard 25-32, fact 32-37,
end 37-43 (21.5 s).

- hook: the groove heard through the club door (low-passed), a message pop for teo's claim and for sol, then a record
  scratch on kit's "name one" that stops the music, and a swell into the turn.
- turn: a clipboard slap over a held string chord, then a pen tick with a rising blip for each guest-list row.
- command: the full disco groove drops in, key ticks while mira types, a send pop, a rising reply chime.
- list: a paper whoosh, then for each of the six struck names a marker zip and a counter blip one step lower
  (14 -> 8), then a string stab and chime on "verified".
- leaderboard: a send pop, three climbing medal bells as the board lands, a sagging two-note muted brass on
  "2nd is fine".
- fact: a string stab on each line, the last with a crash.
- end: a string run up as the logo lands, stabs on the beat, ending on a rolled F#m(add9) that rings to the end.
"""
import sys, wave
import numpy as np
from scipy.signal import butter, sosfilt

SR = 48000
FPS = 60
BEAT = 30 / FPS
TOTAL_BEATS = 43
DUR = TOTAL_BEATS * BEAT
N = int(round(SR * DUR))
rng = np.random.default_rng(1204)

music = np.zeros((N, 2))   # strings, bass, guitar (filtered in the hook)
drums = np.zeros((N, 2))   # drums (filtered in the hook)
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


def saw(f, t):
    return 2 * ((f * t) % 1.0) - 1


# ---------------- drums ----------------
def kick(dur=0.3):
    t = tt(dur)
    f = 50 + 95 * np.exp(-t / 0.03)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.15)
    click = hp(rng.standard_normal(len(t)), 3000) * np.exp(-t / 0.003) * 0.2
    return np.tanh((s + click) * 1.5)


def clap():
    t = tt(0.3)
    n = rng.standard_normal(len(t))
    e = np.zeros(len(t))
    for k, d in enumerate((0, 0.01, 0.02, 0.029)):
        i = int(d * SR)
        e[i:] += np.exp(-(t[: len(t) - i]) / (0.011 if k < 3 else 0.12))
    return bp(n, 1000, 5500) * e * 0.55


def hat(open_=False):
    t = tt(0.3 if open_ else 0.05)
    n = hp(rng.standard_normal(len(t)), 7500)
    return n * np.exp(-t / (0.09 if open_ else 0.012)) * 0.5


def shaker():
    t = tt(0.06)
    n = bp(rng.standard_normal(len(t)), 5000, 11000)
    return n * np.minimum(1, t / 0.008) * np.exp(-t / 0.02) * 0.4


def crash(dur=1.6):
    t = tt(dur)
    n = hp(rng.standard_normal(len(t)), 4500)
    return n * np.exp(-t / 0.5) * 0.4


# ---------------- tonal ----------------
def bass(m, dur=0.22):
    t = tt(dur)
    f = midi(m)
    s = saw(f, t) * 0.6 + np.sin(2 * np.pi * f * t) * 0.7
    cut = 300 + 1600 * np.exp(-t / 0.04)
    out = np.zeros(len(t))
    seg = 480
    for i in range(0, len(t), seg):     # crude swept low-pass, per 10 ms block
        out[i:i + seg] = lp(s[max(0, i - 2000):i + seg], cut[i], 2)[-len(s[i:i + seg]):]
    return np.tanh(out * 1.3) * env(len(t), 0.003, dur * 0.6)


def ks(m, dur=0.12, damp=0.6):
    """Karplus-Strong muted string."""
    f = midi(m)
    p = int(SR / f)
    buf = rng.uniform(-1, 1, p)
    n = int(SR * dur)
    out = np.zeros(n)
    for i in range(n):
        out[i] = buf[i % p]
        buf[i % p] = damp * 0.5 * (buf[i % p] + buf[(i + 1) % p]) + (1 - damp) * buf[i % p] * 0.0
    return lp(hp(out, 200), 3200) * env(n, 0.001, dur * 0.5)


def strings(notes, dur, attack=0.08, bright=3500, release=None):
    t = tt(dur)
    s = np.zeros(len(t))
    for m in notes:
        for det in (-0.09, -0.03, 0.03, 0.09):
            vib = 1 + 0.003 * np.sin(2 * np.pi * 5.5 * t + rng.uniform(0, 6))
            s += saw(midi(m) * 2 ** (det / 12) * vib, t + rng.uniform(0, 0.02))
    s = lp(s / (len(notes) * 4), bright)
    rel = release if release is not None else min(0.15, dur * 0.3)
    e = np.minimum(1, t / attack) * np.minimum(1, np.maximum(0, (dur - t)) / rel)
    return s * e


def chime(m, dur=0.6):
    t = tt(dur)
    f = midi(m)
    s = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t / 0.08)
    return s * env(len(t), 0.002, 0.25)


def bell(m, dur=1.0):
    t = tt(dur)
    f = midi(m)
    s = (np.sin(2 * np.pi * f * t) + 0.5 * np.sin(2 * np.pi * f * 2.0 * t) * np.exp(-t / 0.3)
         + 0.3 * np.sin(2 * np.pi * f * 3.01 * t) * np.exp(-t / 0.12))
    return s * env(len(t), 0.002, 0.45)


# ---------------- effects ----------------
def pop(f=800):
    t = tt(0.07)
    fr = f * (1 + 1.4 * np.exp(-t / 0.008))
    return np.sin(2 * np.pi * np.cumsum(fr) / SR) * env(len(t), 0.001, 0.018)


def tick():
    t = tt(0.025)
    return bp(rng.standard_normal(len(t)), 2500, 7000) * np.exp(-t / 0.004) * 0.7


def scratch(dur=0.42):
    """Record scratch: a buzzy tone whose pitch swings forward, back, forward."""
    t = tt(dur)
    rate = np.interp(t, [0, 0.1, 0.2, 0.3, dur], [1.6, -0.9, 1.3, -0.5, 0.0])
    f = 220 * np.abs(rate) + 30
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = saw(1, ph / (2 * np.pi)) * 0.6 + bp(rng.standard_normal(len(t)), 800, 4000) * 0.5 * np.abs(rate)
    return lp(s, 3500) * np.minimum(1, (dur - t) / 0.05)


def slap():
    t = tt(0.14)
    n = bp(rng.standard_normal(len(t)), 300, 3500) * np.exp(-t / 0.02)
    f = 80 + 60 * np.exp(-t / 0.02)
    return n + np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.06) * 0.6


def pen(dur=0.12):
    """A pen tick on paper: two quick scratchy strokes."""
    t = tt(dur)
    n = bp(rng.standard_normal(len(t)), 2200, 6500)
    e = np.exp(-((t - 0.02) / 0.012) ** 2) * 0.6 + np.exp(-((t - 0.07) / 0.022) ** 2)
    return n * e * 0.7


def zip_(dur=0.16):
    """Marker strike-through: band-passed noise sweeping up."""
    t = tt(dur)
    n = rng.standard_normal(len(t))
    out = np.zeros(len(t))
    seg = 480
    for i in range(0, len(t), seg):
        c = 1500 + 3500 * (t[i] / dur)
        out[i:i + seg] = bp(n[i:i + seg + 300], c * 0.75, c * 1.3)[: len(out[i:i + seg])]
    return out * np.minimum(1, t / 0.01) * np.minimum(1, (dur - t) / 0.03) * 0.8


def whoosh(dur=0.3):
    t = tt(dur)
    n = bp(rng.standard_normal(len(t)), 400, 3000)
    return n * np.sin(np.pi * t / dur) ** 2 * 0.5


def swell(dur):
    t = tt(dur)
    n = bp(rng.standard_normal(len(t)), 600, 6000)
    return n * (t / dur) ** 2.5 * 0.5


def brass(m0, m1, dur=0.45):
    """Muted synth brass with a downward bend (the 'wah-wah')."""
    t = tt(dur)
    f = midi(m0) + (midi(m1) - midi(m0)) * np.clip((t - 0.12) / 0.2, 0, 1)
    ph = np.cumsum(f) / SR
    s = saw(1, ph) * 0.7 + saw(1, ph * 1.003) * 0.5
    wah = 500 + 1400 * np.exp(-t / 0.12)
    out = np.zeros(len(t))
    seg = 480
    for i in range(0, len(t), seg):
        out[i:i + seg] = lp(s[max(0, i - 2000):i + seg], wah[i], 2)[-len(s[i:i + seg]):]
    return out * np.minimum(1, t / 0.02) * np.minimum(1, (dur - t) / 0.08)


# ---------------- harmony ----------------
# F#m9 - Bm9 - E9 - Amaj9, one chord per bar (4 beats)
CHORDS = [(57, 61, 64, 68), (57, 61, 62, 66), (56, 59, 62, 66), (56, 59, 61, 64)]
ROOTS = [42, 47, 40, 45]
SCALE = [66, 68, 69, 71, 73, 76, 78, 80, 81]   # F# minor-ish run


def groove(b0, b1, drums_on=True):
    """Lay the disco groove from beat b0 to b1 (absolute beats)."""
    for bar in range(int(b0) // 4, int(np.ceil(b1 / 4))):
        cb = bar * 4
        ch = CHORDS[bar % 4]
        root = ROOTS[bar % 4]
        # strings: short stab on the and-of-2 and a held chord on 3-4
        for ob, d, g in ((1.5, 0.35, 0.22), (2.5, 1.4, 0.16)):
            b = cb + ob
            if b0 <= b < b1:
                add(music, at(b), strings(ch, min(at(d), at(b1) - at(b))), g, 0.0)
        # octave bass on eighths
        for k in range(8):
            b = cb + k * 0.5
            if b0 <= b < b1:
                add(music, at(b), bass(root + (12 if k % 2 else 0), 0.2), 0.34)
        # chicken-scratch guitar: muted sixteenths, accents on the off-beats
        for k in range(16):
            b = cb + k * 0.25
            if b0 <= b < b1:
                acc = k % 4 == 2
                add(music, at(b), ks(ch[k % 4] + 12, 0.07 if not acc else 0.1, 0.55), 0.22 if acc else 0.1, 0.4)
        if not drums_on:
            continue
        for k in range(4):
            b = cb + k
            if b0 <= b < b1:
                add(drums, at(b), kick(), 0.85)
        for ob in (1, 3):
            b = cb + ob
            if b0 <= b < b1:
                add(drums, at(b), clap(), 0.5, 0.05)
        for k in range(4):
            b = cb + k + 0.5
            if b0 <= b < b1:
                add(drums, at(b), hat(True), 0.13, 0.25)
        for k in range(16):
            b = cb + k * 0.25
            if b0 <= b < b1:
                add(drums, at(b), shaker(), 0.06 if k % 2 else 0.03, -0.3)


# ---- hook (0-6): groove through the door, stopped by a record scratch on "name one" ----
H_MSG = [1.5, 3, 4.25]
groove(0, 4.25)
add(fx, at(0), slap(), 0.35)
add(fx, at(H_MSG[0]), pop(760), 0.45)
add(fx, at(H_MSG[1]), pop(900), 0.42)
add(fx, at(H_MSG[2]) - 0.03, scratch(), 0.5)
add(fx, at(H_MSG[2]) + 0.02, pop(640), 0.35)
add(fx, at(5), swell(at(1)), 0.45)

# ---- turn (6-9): clipboard slap, pen ticks with rising blips ----
add(fx, at(6), slap(), 0.9)
add(music, at(6), strings(CHORDS[0], at(3), attack=0.25, bright=2500), 0.2)
add(music, at(6), bass(ROOTS[0], 0.6), 0.4)
for k, b in enumerate((0.5, 1, 1.5, 2, 2.5)):
    t0 = at(6 + b) - 0.08
    add(fx, t0, pen(), 0.7, rng.uniform(-0.2, 0.2))
    add(fx, t0 + 0.06, chime(SCALE[k] + 12, 0.3), 0.1, 0.2)
add(fx, at(8.5), swell(at(0.5)), 0.3)

# ---- command (9-17): the full groove ----
groove(9, 17)
add(drums, at(9), crash(), 0.5)
C_TYPE, C_SEND, C_REPLY = 9 + 0.5, 9 + 2.75, 9 + 3.5
cmd = ',invites @teo'
t0, t1 = at(C_TYPE), at(C_SEND) - 0.2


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
add(fx, at(C_REPLY), chime(78), 0.24)
add(fx, at(C_REPLY + 0.25), chime(85), 0.22)
add(fx, at(C_REPLY + 0.5), chime(90), 0.2)

# ---- list (17-25): six strikes, the count drops 14 -> 8 ----
groove(17, 25)
add(fx, at(17), whoosh(), 0.5)
for k, b in enumerate((1, 1.5, 2, 3, 3.5, 4.5)):
    add(fx, at(17 + b), zip_(), 0.5, rng.uniform(-0.25, 0.25))
    add(fx, at(17 + b) + 0.03, chime(SCALE[7 - k], 0.35), 0.16)
add(music, at(22.5), strings((61, 64, 68, 73), at(1.5), attack=0.01, bright=5000), 0.24)
add(fx, at(22.5), bell(85), 0.18)

# ---- leaderboard (25-32) ----
groove(25, 32)
add(fx, at(25.25), pop(800), 0.45)
for k, m in enumerate((81, 85, 88)):
    add(fx, at(26 + k * 0.25), bell(m, 0.9), 0.17, -0.3 + 0.3 * k)
add(fx, at(30), brass(64, 62, 0.4), 0.3)
add(fx, at(30.5), brass(61, 57, 0.7), 0.3)

# ---- fact (32-37): a string stab on each line ----
groove(32, 37)
for b, ch, g in ((32, CHORDS[0], 0.24), (32.5, CHORDS[1], 0.24), (33, CHORDS[2], 0.24), (33.75, (61, 64, 68, 73), 0.3)):
    add(music, at(b), strings(ch, 0.35, attack=0.008, bright=5200), g)
add(drums, at(33.75), crash(), 0.45)

# ---- end card (37-43): string run, stabs, rolled F#m(add9) ----
groove(37, 41)
add(drums, at(37), crash(), 0.45)
for k, m in enumerate(SCALE):
    add(music, at(37) + k * 0.055, strings((m,), 0.16, attack=0.01, bright=6000), 0.2)
end_len = DUR - at(41) + 0.05
add(music, at(41), strings((54, 61, 64, 68), end_len, attack=0.05, bright=3200, release=0.8), 0.24)
for k, m in enumerate((42, 49, 54, 57, 61, 68)):
    t = tt(end_len - k * 0.05)
    g = np.sin(2 * np.pi * midi(m) * t) * np.exp(-t / 1.4) * 0.6 + ks(m + 12, len(t) / SR, 0.995) * 0.5
    add(fx, at(41) + k * 0.05, g, 0.12)
add(music, at(41), bass(ROOTS[0], 1.2), 0.45)
add(drums, at(41), kick(), 0.8)
add(fx, at(41), bell(81, 2.0), 0.14)

# hook: everything before the turn heard through the club door
cut = int(at(6) * SR)
for ch in range(2):
    music[:cut, ch] = lp(music[:cut, ch], 600, 4)
    drums[:cut, ch] = lp(drums[:cut, ch], 600, 4)

mix = music * 0.9 + drums * 0.8 + fx
# a gentle fade on the very end
fade = int(0.3 * SR)
mix[-fade:] *= np.linspace(1, 0, fade)[:, None] ** 0.5
mix = np.tanh(mix * 1.1) / 1.1
mix /= np.max(np.abs(mix)) / 0.89

out = sys.argv[1] if len(sys.argv) > 1 else 'sound.wav'
with wave.open(out, 'wb') as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((mix * 32767).astype('<i2').tobytes())
print(out, f'{DUR:.3f}s')
