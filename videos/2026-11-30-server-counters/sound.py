#!/usr/bin/env python3
"""Original sound for the server counters video (all synthesised, no samples, no music licence needed).

Usage: python3 sound.py out.wav
Then:  python3 tools/finish_audio.py silent.mp4 out.wav final.mp4

124.14 BPM synth-pop in E minor (Em9 - Cmaj7 - G6 - Dsus2), 29 video frames a beat. Shots in beats, as in index.html:
hook 0-7, turn 7-10, command 10-18, result 18-30, fact 30-36, end 36-43 (20.783 s).

- hook: the groove muffled behind a low-pass, four "how many?" pops that never agree, a felt thud and a sagging
  two-note synth on "Nobody knew."
- turn: a reverse swell into the tally counter's click (press and release).
- command: the full groove (gated snare, eighth-note octave bass, saw pad, hats), key ticks, a send pop, a reply chime.
- result: two join blips, a tick as the kicker flips, an odometer ratchet that speeds up and slows down as the
  wheels roll 0998 -> 1000, then a clunk, a bright stab and a crash at 1000; a pop for mira's message.
- fact: a pluck per chip, climbing the E minor pentatonic.
- end: a bell-lead hook over the groove, ending on a rolled Em9.
"""
import sys, wave
import numpy as np
from scipy.signal import butter, sosfilt

SR = 48000
FPS = 60
BEAT = 29 / FPS
TOTAL_BEATS = 43
DUR = TOTAL_BEATS * BEAT
N = int(round(SR * DUR))
rng = np.random.default_rng(1130)

music = np.zeros((N, 2))   # the groove (filtered in the hook)
fx = np.zeros((N, 2))      # sound effects, never filtered


def at(b):
    return b * BEAT


def env(n, attack=0.002, decay=0.08):
    t = np.arange(n) / SR
    return np.minimum(1, t / max(attack, 1e-5)) * np.exp(-t / decay)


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


def saw(freq, dur, detune=0.0):
    n = int(SR * dur)
    t = np.arange(n) / SR
    out = np.zeros(n)
    for d in (-detune, 0.0, detune):
        ph = (freq * (1 + d) * t + rng.random()) % 1.0
        out += 2 * ph - 1
    return out / 3


# ---------------- instruments ----------------
def kick():
    n = int(SR * 0.4)
    t = np.arange(n) / SR
    f = 48 + 110 * np.exp(-t * 28)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.001, 0.16)
    click = hp(rng.standard_normal(n), 2500) * env(n, 0.0003, 0.004) * 0.3
    return body + click


def gated_snare():
    # a big snare through a hard gate: noise and a body, held flat, then cut off
    n = int(SR * 0.26)
    t = np.arange(n) / SR
    noise = bp(rng.standard_normal(n), 900, 7000)
    body = np.sin(2 * np.pi * 190 * t) * np.exp(-t * 30)
    gate = np.minimum(1, t / 0.002) * np.where(t < 0.2, 1 - 0.35 * t / 0.2, np.maximum(0, 1 - (t - 0.2) / 0.012) * 0.65)
    verb = lp(rng.standard_normal(n), 5000) * 0.5
    return (noise * 0.8 + verb * 0.45) * gate + body * 0.7


def hat(open_=False):
    n = int(SR * (0.16 if open_ else 0.05))
    return hp(rng.standard_normal(n), 7500) * env(n, 0.0005, 0.06 if open_ else 0.014)


def crash():
    n = int(SR * 1.8)
    return hp(rng.standard_normal(n), 4500) * env(n, 0.001, 0.55)


def bass_note(m, dur):
    s = saw(midi(m), dur, 0.003)
    s = lp(s, 900)
    n = len(s)
    return s * env(n, 0.003, dur * 0.7) * np.minimum(1, (n - np.arange(n)) / (SR * 0.01))


def pad_chord(ms, dur):
    n = int(SR * dur)
    out = np.zeros(n)
    for m in ms:
        out += saw(midi(m), dur, 0.006)
    out = lp(out, 2200)
    t = np.arange(n) / SR
    shape = np.minimum(1, t / 0.08) * np.minimum(1, (dur - t) / 0.12)
    return out * shape / len(ms)


def bell(freq, dur=0.9):
    # two-operator FM bell
    n = int(SR * dur)
    t = np.arange(n) / SR
    idx = 3.0 * np.exp(-t * 6)
    s = np.sin(2 * np.pi * freq * t + idx * np.sin(2 * np.pi * freq * 3.5 * t))
    return s * env(n, 0.002, 0.35)


def pluck(freq, dur=0.35):
    s = saw(freq, dur, 0.002)
    n = len(s)
    t = np.arange(n) / SR
    s = lp(s, 3200)
    return s * env(n, 0.001, 0.09)


def pop(freq):
    n = int(SR * 0.16)
    t = np.arange(n) / SR
    f = freq * (1 + 0.5 * np.exp(-t * 60))
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.001, 0.045)


def key_tick():
    n = int(SR * 0.03)
    return bp(rng.standard_normal(n), 1800, 6000) * env(n, 0.0004, 0.005)


def mech_click(bright=1.0):
    # a tally counter / odometer click: a short metallic tick with a woody knock
    n = int(SR * 0.06)
    t = np.arange(n) / SR
    tick = bp(rng.standard_normal(n), 2500, 9000) * env(n, 0.0002, 0.004)
    knock = np.sin(2 * np.pi * 620 * bright * t) * env(n, 0.0005, 0.012)
    return tick * 0.9 + knock * 0.5


def thud():
    n = int(SR * 0.5)
    t = np.arange(n) / SR
    f = 70 + 40 * np.exp(-t * 18)
    return lp(np.sin(2 * np.pi * np.cumsum(f) / SR), 300) * env(n, 0.004, 0.14)


def swell(dur):
    n = int(SR * dur)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    out = np.zeros(n)
    # rising band-passed noise in four slices
    for k in range(8):
        a, b = k * n // 8, (k + 1) * n // 8
        lo = 300 * 2 ** (k * 0.5)
        out[a:b] = bp(noise[a:b], lo, min(lo * 3, 20000))
    return out * (t / dur) ** 2.2


def chime(freq):
    return sum(bell(freq * r, 1.4) * g for r, g in ((1, 1), (1.5, 0.45), (2, 0.25)))


# ---------------- the groove ----------------
# chord per bar (4 beats): Em9, Cmaj7, G6, Dsus2; pad voicings and bass roots
CHORDS = [
    ([52, 55, 59, 62, 66], 40),   # Em9: E G B D F#
    ([48, 52, 55, 59, 62], 36),   # Cmaj7(add9)
    ([50, 55, 59, 64], 43),       # G6
    ([50, 54, 57, 62, 64], 38),   # D(add9)
]

drums_from = 10      # full kit from the command shot
for bar in range(int(np.ceil(TOTAL_BEATS / 4))):
    b0 = bar * 4
    chord, root = CHORDS[bar % 4]
    if b0 >= TOTAL_BEATS:
        break
    length = min(4, TOTAL_BEATS - 2 - b0) if b0 < TOTAL_BEATS - 2 else 0
    if length > 0 and b0 < 36:
        add(music, at(b0), pad_chord(chord, at(length)), 0.22)
    for e in range(8):
        b = b0 + e * 0.5
        if b >= 36:
            break
        m = root + (12 if e % 2 else 0)
        add(music, at(b), bass_note(m, BEAT * 0.45), 0.32)

for b in range(TOTAL_BEATS):
    if b >= 36:
        break
    # hook and turn: soft kick only; full kit from the command shot (no kick on the turn's last beat, for the swell)
    if b < drums_from:
        if b % 2 == 0 and b < 7:
            add(music, at(b), kick(), 0.5)
        continue
    add(music, at(b), kick(), 0.75)
    if b % 4 in (1, 3):
        add(music, at(b), gated_snare(), 0.42)
    if b % 4 == 2:
        add(music, at(b + 0.5), kick(), 0.45)
    for h in (0, 0.5):
        add(music, at(b + h), hat(open_=(h == 0.5 and b % 4 == 3)), 0.13 if h else 0.09, 0.25)

# end card: bell-lead hook over a last bar, then a rolled Em9
lead = [(36, 71), (36.5, 74), (37, 76), (38, 74), (38.5, 71), (39, 69)]
for b, m in lead:
    add(fx, at(b), bell(midi(m)), 0.16, -0.15)
for b in range(36, 40):
    add(music, at(b), kick(), 0.65)
    if b % 4 in (1, 3):
        add(music, at(b), gated_snare(), 0.36)
    add(music, at(b + 0.5), hat(), 0.1, 0.25)
add(music, at(36), pad_chord(CHORDS[1][0], at(2)), 0.2)
add(music, at(38), pad_chord(CHORDS[3][0], at(2)), 0.2)
for k, m in enumerate([40, 52, 55, 59, 62, 66, 71]):        # rolled Em9 at beat 40
    add(music, at(40) + k * 0.035, pad_chord([m], at(3) - k * 0.035), 0.3 if k else 0.4)
    add(fx, at(40) + k * 0.035, pluck(midi(m + 12), 1.2), 0.06, (k - 3) * 0.1)
add(music, at(40), bass_note(28, at(2.5)), 0.4)
add(fx, at(40), crash(), 0.12)

# hook: the groove is behind a wall; it opens on the turn's swell and is full from the command shot
cut = np.ones(N)
t = np.arange(N) / SR
open_t = (t - at(7)) / (at(10) - at(7))
mix_open = np.clip(open_t, 0, 1) ** 2
muffled = np.stack([lp(music[:, 0], 650, 4), lp(music[:, 1], 650, 4)], axis=1)
music = muffled * (1 - mix_open)[:, None] * 0.9 + music * mix_open[:, None]

# ---------------- effects on the shot list ----------------
# hook: four "how many?" pops that never agree
for b, f, pan in ((0.5, 880, -0.3), (1.5, 740, 0.25), (2.5, 990, -0.15), (3.5, 660, 0.3)):
    add(fx, at(b), pop(f), 0.3, pan)
add(fx, at(4.5), thud(), 0.75)
for k, m in enumerate((64, 62)):                     # a sagging two-note synth: E, then a flat D
    n = int(SR * 0.42)
    tt = np.arange(n) / SR
    f = midi(m) * (1 - 0.03 * (tt / 0.42) * k)
    s = np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR)) * 0.5 + np.sin(2 * np.pi * np.cumsum(f) / SR) * 0.5
    add(fx, at(4.75 + k * 0.75), lp(s, 1600) * env(n, 0.01, 0.25), 0.11)

# turn: reverse swell into the tally click
add(fx, at(7), swell(at(3) - 0.02), 0.22)
add(fx, at(8) - 0.05, mech_click(0.8), 0.7)
add(fx, at(8) + 0.1, mech_click(1.15), 0.55)
add(fx, at(8), bell(midi(76), 0.6), 0.12)

# command: key ticks (20 characters, eased like the typing), send pop, reply chime
CMD_LEN = 20
start, end = at(10.5), at(13) - 0.15
for c in range(CMD_LEN):
    u = (c + 0.5) / CMD_LEN
    # invert the in-out ease used for typing so each tick lands as its character appears
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = (lo + hi) / 2
        e = 8 * mid ** 4 if mid < 0.5 else 1 - (-2 * mid + 2) ** 4 / 2
        lo, hi = (mid, hi) if e < u else (lo, mid)
    add(fx, start + lo * (end - start) + rng.uniform(-0.004, 0.004), key_tick(), 0.45, rng.uniform(-0.25, 0.25))
add(fx, at(13), pop(620), 0.3)
add(fx, at(14), chime(midi(71)), 0.2)

# result: two join blips, the kicker tick, the odometer ratchet, the clunk and stab at 1000, mira's pop
for b, (f1, f2) in ((19, (660, 990)), (20, (740, 1110))):
    add(fx, at(b), pop(f1), 0.28, -0.2)
    add(fx, at(b) + 0.07, pop(f2), 0.22, 0.2)
add(fx, at(22), mech_click(1.3), 0.35)
roll0, roll_d = at(23), at(1.5)
ticks = 16
for k in range(ticks):
    u = (k + 0.5) / ticks
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = (lo + hi) / 2
        e = 8 * mid ** 4 if mid < 0.5 else 1 - (-2 * mid + 2) ** 4 / 2
        lo, hi = (mid, hi) if e < u else (lo, mid)
    add(fx, roll0 + lo * roll_d, mech_click(0.9 + 0.4 * u), 0.5, (k % 2 - 0.5) * 0.3)
add(fx, at(24.5), mech_click(0.7), 0.9)
add(fx, at(24.5), kick(), 0.5)
for m in (64, 67, 71, 74, 78):                      # bright Em9 stab
    add(fx, at(24.5), pluck(midi(m), 0.6), 0.09)
add(fx, at(24.5), crash(), 0.16)
add(fx, at(26), pop(880), 0.28, 0.2)

# fact: a pluck per chip, climbing the E minor pentatonic
PENTA = [64, 67, 69, 71, 74, 76, 79, 81, 83, 86, 88, 91, 93]
for i, m in enumerate(PENTA):
    add(fx, at(30.75 + i * 0.25), pluck(midi(m)), 0.13, (i - 6) * 0.05)

# end card: a chime as the logo lands
add(fx, at(36), chime(midi(76)), 0.14)

mix = music * 0.9 + fx
fade = np.minimum(1, (N - np.arange(N)) / (SR * 0.6))
mix *= fade[:, None]
mix /= max(1e-9, np.abs(mix).max()) / 0.8
with wave.open(sys.argv[1], 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix * 32767).astype('<i2').tobytes())
print(sys.argv[1], f'{DUR:.3f}s')
