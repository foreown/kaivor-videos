#!/usr/bin/env python3
"""Original sound for the undo video (all synthesised, no samples, no music licence needed).

Usage: python3 sound.py out.wav
Then:  python3 tools/finish_audio.py silent.mp4 out.wav final.mp4

112.5 BPM (32 video frames a beat) A-major city pop (Dmaj9 - C#m7 - Bm9 - E13, IV-iii-ii-V): an FM electric piano
playing pushed chords, a synth slap bass with octave pops, a gated-reverb snare on 2 and 4, a punchy kick, sixteenth
hats, a tambourine on the off-beats and a bright detuned-saw brass section for stabs.
Shots in beats, as in index.html: hook 0-8, turn 8-11, undo 11-20, right ban 20-25, fact 25-31, end 31-37 (19.73 s).

- hook: the groove plays clean; a send pop for teo's ban and a reply chime for Kaivor's "Banned mira", a pop for
  mira_x's spam, then a tape stop on teo's "wait" that winds the music down to nothing, a felt thud and a sagging
  two-note electric piano on "that was the wrong mira".
- turn: a cassette deck clunk, then the hook's own music rewinding: played backwards, fast and squeaky, slowing as the
  reels on screen slow, with a second clunk at the end.
- undo: the groove drops back in with a crash; key ticks while teo types `,undo`, a send pop, a soft two-note question
  for Kaivor's "Unban?" prompt, a mouse click and chime on Confirm, a rising three-note chime for "Unbanned mira".
- right ban: a send pop, a reply chime, a pop for kit.
- fact: a brass stab on each headline line, a climbing pentatonic pluck for each of the six chips.
- end: a crash and an electric piano run as the logo lands, brass stabs, ending on a rolled Amaj9 that rings out.
"""
import sys, wave
import numpy as np
from scipy.signal import butter, sosfilt

SR = 48000
FPS = 60
BEAT = 32 / FPS
TOTAL_BEATS = 37
DUR = TOTAL_BEATS * BEAT
N = int(round(SR * DUR))
rng = np.random.default_rng(1205)

music = np.zeros((N, 2))
drums = np.zeros((N, 2))
fx = np.zeros((N, 2))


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
    return sosfilt(butter(order, f, 'low', fs=SR, output='sos'), x, axis=0)


def hp(x, f, order=2):
    return sosfilt(butter(order, f, 'high', fs=SR, output='sos'), x, axis=0)


def bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], 'band', fs=SR, output='sos'), x, axis=0)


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
def kick(dur=0.32):
    t = tt(dur)
    f = 48 + 110 * np.exp(-t / 0.025)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.14)
    click = hp(rng.standard_normal(len(t)), 2500) * np.exp(-t / 0.004) * 0.25
    return np.tanh((s + click) * 1.6)


def snare():
    """80s gated-reverb snare: a tonal crack, then a noise plateau cut off hard."""
    t = tt(0.32)
    body = np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.04) * 0.6
    n = bp(rng.standard_normal(len(t)), 900, 7500)
    gate = np.where(t < 0.2, 0.55 + 0.45 * np.exp(-t / 0.02), 0.55 * np.exp(-(t - 0.2) / 0.012))
    return (body + n * gate * 0.7) * np.minimum(1, t / 0.001)


def hat(open_=False):
    t = tt(0.22 if open_ else 0.045)
    n = hp(rng.standard_normal(len(t)), 8000)
    return n * np.exp(-t / (0.07 if open_ else 0.01)) * 0.5


def tamb():
    t = tt(0.12)
    n = bp(rng.standard_normal(len(t)), 6000, 12000)
    jingles = 1 + 0.6 * np.sin(2 * np.pi * 37 * t)
    return n * jingles * np.minimum(1, t / 0.004) * np.exp(-t / 0.04) * 0.4


def crash(dur=1.8):
    t = tt(dur)
    n = hp(rng.standard_normal(len(t)), 4200)
    return n * np.exp(-t / 0.55) * 0.4


# ---------------- tonal ----------------
def ep(m, dur=0.6, vel=1.0):
    """FM electric piano: a 1:1 pair for the body plus a 14:1 'tine' that dies fast."""
    t = tt(dur)
    f = midi(m)
    idx = 1.6 * vel * np.exp(-t / 0.35) + 0.25
    body = np.sin(2 * np.pi * f * t + idx * np.sin(2 * np.pi * f * t))
    tine = np.sin(2 * np.pi * f * 14 * t) * np.exp(-t / 0.012) * 0.18 * vel
    trem = 1 + 0.08 * np.sin(2 * np.pi * 5 * t)
    return (body * trem + tine) * env(len(t), 0.002, 0.7) * np.minimum(1, (dur - t) / 0.04)


def ep_chord(notes, dur, vel=1.0, strum=0.012):
    out = np.zeros(int(SR * (dur + strum * len(notes))))
    for k, m in enumerate(notes):
        s = ep(m, dur, vel)
        i = int(k * strum * SR)
        out[i:i + len(s)] += s
    return out / len(notes) * 1.6


def slap(m, dur=0.2, pop=False):
    """Synth slap bass: a saw through a fast-closing filter; the 'pop' is brighter and shorter."""
    t = tt(dur)
    f = midi(m)
    s = saw(f, t) * 0.7 + np.sin(2 * np.pi * f * t) * 0.8
    top = 3800 if pop else 1900
    cut = 260 + top * np.exp(-t / (0.018 if pop else 0.035))
    out = np.zeros(len(t))
    seg = 480
    for i in range(0, len(t), seg):
        out[i:i + seg] = lp(s[max(0, i - 2000):i + seg], cut[i], 2)[-len(s[i:i + seg]):]
    return np.tanh(out * 1.6) * env(len(t), 0.002, dur * 0.55)


def brass(notes, dur=0.32, bright=4200):
    t = tt(dur)
    s = np.zeros(len(t))
    for m in notes:
        for det in (-0.08, 0.0, 0.08):
            s += saw(midi(m) * 2 ** (det / 12), t + rng.uniform(0, 0.01))
    cut = 900 + bright * np.minimum(1, t / 0.03) * np.exp(-t / 0.18)
    out = np.zeros(len(t))
    seg = 480
    for i in range(0, len(t), seg):
        out[i:i + seg] = lp(s[max(0, i - 2000):i + seg], cut[i], 2)[-len(s[i:i + seg]):]
    e = np.minimum(1, t / 0.012) * np.minimum(1, np.maximum(0, dur - t) / 0.06)
    return out / (len(notes) * 3) * e


def chime(m, dur=0.6):
    t = tt(dur)
    f = midi(m)
    s = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * f * 3.0 * t) * np.exp(-t / 0.07)
    return s * env(len(t), 0.002, 0.25)


def pluck(m, dur=0.4):
    t = tt(dur)
    f = midi(m)
    s = saw(f, t) * 0.5 + np.sin(2 * np.pi * f * t)
    return lp(s, 2600) * env(len(t), 0.002, 0.12)


# ---------------- effects ----------------
def pop(f=800):
    t = tt(0.07)
    fr = f * (1 + 1.4 * np.exp(-t / 0.008))
    return np.sin(2 * np.pi * np.cumsum(fr) / SR) * env(len(t), 0.001, 0.018)


def tick():
    t = tt(0.025)
    return bp(rng.standard_normal(len(t)), 2500, 7000) * np.exp(-t / 0.004) * 0.7


def click():
    t = tt(0.04)
    a = bp(rng.standard_normal(len(t)), 1800, 6000) * np.exp(-t / 0.003)
    b = np.zeros(len(t))
    i = int(0.018 * SR)
    b[i:] = bp(rng.standard_normal(len(t) - i), 1500, 5000) * np.exp(-t[: len(t) - i] / 0.003) * 0.6
    return a + b


def thud():
    t = tt(0.35)
    f = 70 + 40 * np.exp(-t / 0.03)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.09) + lp(rng.standard_normal(len(t)), 400) * np.exp(-t / 0.03) * 0.4


def clunk():
    """Cassette deck key going down: a plastic click and a low mechanical knock."""
    t = tt(0.2)
    knock = np.sin(2 * np.pi * np.cumsum(120 + 80 * np.exp(-t / 0.01)) / SR) * np.exp(-t / 0.05)
    snap = bp(rng.standard_normal(len(t)), 1200, 5000) * np.exp(-t / 0.006)
    return knock * 0.7 + snap * 0.8


def whoosh(dur=0.3):
    t = tt(dur)
    n = bp(rng.standard_normal(len(t)), 500, 3500)
    return n * np.sin(np.pi * t / dur) ** 2 * 0.5


def varispeed(src, rate):
    """Play `src` (n x 2) with a per-output-sample playback rate (may be negative)."""
    pos = np.cumsum(rate)
    pos = np.clip(pos, 0, len(src) - 2)
    i = pos.astype(int)
    fr = (pos - i)[:, None]
    return src[i] * (1 - fr) + src[i + 1] * fr


# ---------------- harmony ----------------
CHORDS = [(54, 57, 61, 64), (52, 56, 59, 61), (50, 54, 57, 61), (50, 56, 61, 66)]   # Dmaj9 C#m7 Bm9 E13
ROOTS = [38, 37, 35, 40]
PENTA = [69, 71, 73, 76, 78, 81, 83, 85]   # A major pentatonic


def groove(b0, b1, drums_on=True, keys_on=True):
    for bar in range(int(b0) // 4, int(np.ceil(b1 / 4))):
        cb = bar * 4
        ch, root = CHORDS[bar % 4], ROOTS[bar % 4]
        if keys_on:
            # pushed chords: on 1, the and-of-2 (anticipating 3), and a short one on the and-of-4
            for ob, d, v in ((0, 0.9, 1.0), (1.5, 1.2, 0.85), (3.5, 0.35, 0.7)):
                b = cb + ob
                if b0 <= b < b1:
                    add(music, at(b), ep_chord(ch, min(at(d), at(b1) - at(b)) + 0.02, v), 0.32, -0.15)
        # slap bass: root, octave pop on the 'a' of 1, root on 2-and, pop on 3, ghost root on 4 and its 'e'
        for ob, octave, popd in ((0, 0, False), (0.75, 12, True), (1.5, 0, False), (2, 12, True), (2.75, 0, False),
                                 (3, 0, False), (3.5, 7, False)):
            b = cb + ob
            if b0 <= b < b1:
                add(music, at(b), slap(root + octave, 0.16 if popd else 0.22, popd), 0.36 if not popd else 0.3)
        if not drums_on:
            continue
        for ob in (0, 2, 2.75):
            b = cb + ob
            if b0 <= b < b1:
                add(drums, at(b), kick(), 0.85 if ob != 2.75 else 0.6)
        for ob in (1, 3):
            b = cb + ob
            if b0 <= b < b1:
                add(drums, at(b), snare(), 0.55, 0.05)
        for k in range(16):
            b = cb + k * 0.25
            if b0 <= b < b1:
                add(drums, at(b), hat(k % 8 == 6), 0.12 if k % 2 == 0 else 0.07, 0.3)
        for k in range(4):
            b = cb + k + 0.5
            if b0 <= b < b1:
                add(drums, at(b), tamb(), 0.16, -0.35)


def inout(x):
    x = min(1, max(0, x))
    return 8 * x ** 4 if x < 0.5 else 1 - (-2 * x + 2) ** 4 / 2


def type_ticks(cmd, t0, t_send):
    t1 = t_send - 0.15
    shown = 0
    for f in range(int(t0 * FPS), int(t_send * FPS)):
        n = int(np.ceil(len(cmd) * inout((f / FPS - t0) / (t1 - t0))))
        if n > shown and cmd[n - 1] != ' ':
            add(fx, f / FPS, tick(), 0.3, rng.uniform(-0.3, 0.3))
        shown = max(shown, n)


# ---- hook (0-8): clean groove, then a tape stop on "wait" ----
STOP = 5.5
groove(0, STOP + 1.5)
add(drums, at(0), crash(), 0.3)
add(fx, at(1.5), pop(780), 0.45)                       # teo's ban
add(fx, at(2.25), chime(81), 0.2)                      # Kaivor: Banned mira
add(fx, at(2.25) + 0.12, chime(85), 0.18)
add(fx, at(4), pop(920), 0.42)                         # mira_x spams again
add(fx, at(6.25), thud(), 0.5)                         # "that was the wrong mira"
add(fx, at(6.25) + 0.02, ep(64, 0.35, 0.6), 0.18)
add(fx, at(6.75), ep(61, 0.7, 0.5), 0.16)
add(fx, at(7.25), whoosh(at(0.75)), 0.35)

# ---- turn (8-11): cassette clunk and the hook rewinding ----
add(fx, at(8), clunk(), 0.8)
add(fx, at(10.75), clunk(), 0.55)

# ---- undo (11-20) ----
groove(11, 20)
add(drums, at(11), crash(), 0.45)
U = 11
type_ticks(',undo', at(U + 0.25), at(U + 1.25))
add(fx, at(U + 1.25), pop(780), 0.5)
add(fx, at(U + 2), chime(76, 0.5), 0.16)               # "Unban?" a soft open question
add(fx, at(U + 2) + 0.14, chime(78, 0.6), 0.14)
add(fx, at(U + 2.5), whoosh(at(1.2)), 0.12, 0.3)       # the cursor travelling
add(fx, at(U + 3.75), click(), 0.75)                   # Confirm
add(fx, at(U + 3.75) + 0.03, chime(83, 0.4), 0.15)
for k, m in enumerate((81, 85, 88)):                   # Unbanned mira
    add(fx, at(U + 5 + k * 0.25), chime(m, 0.7), 0.2, -0.2 + 0.2 * k)

# ---- right ban (20-25) ----
groove(20, 25)
add(fx, at(20 + 1.25), pop(800), 0.48)
add(fx, at(20 + 2), chime(81), 0.2)
add(fx, at(20 + 2) + 0.12, chime(85), 0.18)
add(fx, at(20 + 3.25), pop(700), 0.4)

# ---- fact (25-31) ----
groove(25, 31)
add(music, at(25), brass((61, 64, 69, 73), 0.34), 0.5, 0.1)
add(music, at(25.5), brass((64, 68, 71, 76), 0.5), 0.5, 0.1)
add(drums, at(25), crash(), 0.35)
for k, b in enumerate((26.25, 26.5, 26.75, 27, 27.25, 27.5)):
    add(fx, at(b), pluck(PENTA[k], 0.35), 0.16, -0.3 + 0.12 * k)

# ---- end (31-37): run, stabs, rolled Amaj9 ----
groove(31, 35)
add(drums, at(31), crash(), 0.45)
for k, m in enumerate(PENTA):
    add(music, at(31) + k * 0.05, ep(m, 0.3, 0.9), 0.16, 0.2)
add(music, at(33.5), brass((61, 64, 68, 73), 0.3), 0.42)
add(music, at(34.5), brass((62, 66, 69, 74), 0.3), 0.42)
end_len = DUR - at(35) + 0.05
for k, m in enumerate((45, 52, 56, 59, 61, 64, 68)):   # Amaj9, rolled
    add(music, at(35) + k * 0.045, ep(m, end_len - k * 0.045, 0.8), 0.13)
add(music, at(35), slap(33, 1.4), 0.4)
add(drums, at(35), kick(), 0.8)
add(drums, at(35), crash(2.4), 0.35)
add(fx, at(35) + 0.3, chime(88, 1.2), 0.1)

# ---- tape stop and rewind ----
bed = music * 0.9 + drums * 0.8
i0, i1, i8 = int(at(STOP) * SR), int((at(STOP) + 0.6) * SR), int(at(8) * SR)
src = bed[i0:i0 + int(1.0 * SR)].copy()
rate = np.linspace(1, 0, i1 - i0) ** 1.4
stopped = varispeed(src, rate) * np.linspace(1, 0.6, i1 - i0)[:, None]
bed[i0:i1] = lp(stopped, 5000)
bed[i1:i8] = 0
# rewind: the hook's own music backwards, fast then slowing like the reels (index.html: out4 over 3 beats)
hook_audio = bed[:i0][::-1].copy()
r0, r1 = int(at(8.05) * SR), int(at(10.7) * SR)
tr = np.arange(r1 - r0) / (r1 - r0)
speed = 4.2 - 3.2 * (1 - (1 - tr) ** 4)                 # 4.2x down to 1x
rew = varispeed(hook_audio, speed)
rew = bp(rew, 500, 7000) * (np.minimum(1, tr / 0.05) * np.minimum(1, (1 - tr) / 0.12))[:, None]
bed[r0:r1] += rew * 1.5

mix = bed + fx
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
