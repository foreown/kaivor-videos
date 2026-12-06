#!/usr/bin/env python3
"""Original sound for the find-a-time video (all synthesised, no samples, no music licence needed).

Usage: python3 sound.py out.wav
Then:  python3 tools/finish_audio.py silent.mp4 out.wav final.mp4

92.31 BPM (39 video frames a beat) E-major dembow (E - C#m - A - B, one bar each): a kick on every beat, the
dembow rim pattern (the "a" of 1 and the "and" of 2 in every two beats), sixteenth shakers with a swing, a sine sub
bass on the same tresillo push, a "choir" pad made from detuned saws through vowel formants, and an ocarina lead
(sine with breath noise and a late vibrato). A short room reverb on the music bus.
Shots in beats, as in index.html: hook 0-4, turn 4-6, action 6-11, answer 11-18, result 18-23, fact 23-27,
end 27-32 (20.8 s).

- hook: the groove is heard through a wall (low-passed, no lead), a message pop for each of the six chat lines,
  each a little higher, the last one ("i give up") answered by a sagging two-note ocarina.
- turn: the groove stops; a clock-winding ratchet, then four wall-clock bells (one per city, E - G# - B - E),
  each as its clock's hands land, and a reverse swell into the drop.
- action: the full groove drops in with a crash; key ticks while mira types, a send pop, a two-note chime as the
  poll appears.
- answer: a mouse click on "Add my times", a soft swoosh for the form, key ticks for "New York" and the hours,
  a click on Submit and a rising three-note chime for "Saved".
- result: three climbing blips as the answers go 2, 3, 4, then a choir swell and a bell chord for "4 of 4 free".
- fact: the drums thin out to kick and shaker; one bell per clock row, building an Emaj9.
- end: a crash and an ocarina run as the logo lands, ending on a rolled Emaj9 that rings out.
"""
import sys, wave
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve

SR = 48000
FPS = 60
BEAT = 39 / FPS
TOTAL_BEATS = 32
DUR = TOTAL_BEATS * BEAT
N = int(round(SR * DUR))
rng = np.random.default_rng(1206)

# shot starts in beats
HOOK, TURN, ACTION, ANSWER, RESULT, FACT, END = 0, 4, 6, 11, 18, 23, 27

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


def saw(f, t):
    return 2 * ((f * t) % 1.0) - 1


# ---------------- drums ----------------
def kick(dur=0.36):
    t = tt(dur)
    f = 45 + 95 * np.exp(-t / 0.03)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.17)
    click = hp(rng.standard_normal(len(t)), 3000) * np.exp(-t / 0.003) * 0.2
    return np.tanh((s + click) * 1.5)


def rim():
    """A tight reggaeton snare: a woody rim tone plus a short noise crack."""
    t = tt(0.16)
    tone = np.sin(2 * np.pi * 410 * t) * np.exp(-t / 0.018) * 0.7 + np.sin(2 * np.pi * 1630 * t) * np.exp(-t / 0.008) * 0.3
    n = bp(rng.standard_normal(len(t)), 1500, 8000) * np.exp(-t / 0.035) * 0.75
    return (tone + n) * np.minimum(1, t / 0.0008)


def shaker(accent=False):
    t = tt(0.09)
    n = bp(rng.standard_normal(len(t)), 5000, 13000)
    a = np.minimum(1, t / (0.012 if accent else 0.006))
    return n * a * np.exp(-t / 0.028) * (0.5 if accent else 0.3)


def crash(dur=2.0):
    t = tt(dur)
    n = hp(rng.standard_normal(len(t)), 3800)
    return n * np.exp(-t / 0.6) * 0.38


# ---------------- tonal voices ----------------
CHORDS = [  # (bass root, pad notes)
    (40, [64, 68, 71, 75]),   # Emaj7
    (37, [61, 64, 68, 71]),   # C#m7
    (45, [64, 69, 73, 76]),   # Aadd9-ish (A C# E + E)
    (47, [63, 66, 71, 73]),   # B6/add9 colour (B D# F# C#)
]


def sub(f, dur):
    t = tt(dur)
    s = np.sin(2 * np.pi * f * t) + 0.18 * np.sin(4 * np.pi * f * t)
    e = np.minimum(1, t / 0.006) * np.exp(-t / (dur * 0.9)) * np.minimum(1, (dur - t) / 0.02 + 0.0)
    return np.tanh(s * 1.3) * np.clip(e, 0, 1)


FORMANTS = {'ah': [(700, 1.0), (1220, 0.5), (2600, 0.25)], 'oo': [(320, 1.0), (800, 0.45), (2300, 0.12)]}


def choir(notes, dur, vowel='oo', atk=0.25):
    t = tt(dur)
    src = np.zeros(len(t))
    for m in notes:
        for d in (-0.11, 0.0, 0.12):
            f = midi(m + d)
            vib = 1 + 0.004 * np.sin(2 * np.pi * (5.1 + d) * t + m)
            src += saw(f, t * vib) / 3
    out = np.zeros(len(t))
    for fc, g in FORMANTS[vowel]:
        out += bp(src, fc * 0.82, fc * 1.18) * g
    e = np.minimum(1, t / atk) * np.minimum(1, (dur - t) / 0.3)
    return out * np.clip(e, 0, 1) / len(notes)


def ocarina(m, dur, bend=0.0):
    t = tt(dur)
    f = midi(m) * (1 + bend * np.minimum(1, t / dur)) * (1 + 0.012 * np.sin(2 * np.pi * 5.6 * t) * np.minimum(1, np.maximum(0, t - 0.12) / 0.2))
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = np.sin(ph) + 0.08 * np.sin(2 * ph) + 0.03 * np.sin(3 * ph)
    breath = bp(rng.standard_normal(len(t)), midi(m) * 0.8, midi(m) * 3.0) * 0.08
    e = np.minimum(1, t / 0.035) * np.minimum(1, (dur - t) / 0.06)
    return (s + breath) * np.clip(e, 0, 1)


def bell(m, dur=1.6, idx=3.0):
    t = tt(dur)
    f = midi(m)
    mod = np.sin(2 * np.pi * f * 1.4 * t) * idx * np.exp(-t / 0.25)
    s = np.sin(2 * np.pi * f * t + mod) * np.exp(-t / 0.7) + 0.25 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t / 0.18)
    return s * np.minimum(1, t / 0.002)


def pop(f0=900, dur=0.09):
    t = tt(dur)
    f = f0 * (1 + 0.6 * np.exp(-t / 0.01))
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.025) * np.minimum(1, t / 0.0015)


def key():
    t = tt(0.03)
    return bp(rng.standard_normal(len(t)), 2500, 9000) * np.exp(-t / 0.005) * 0.6


def click():
    t = tt(0.05)
    a = bp(rng.standard_normal(len(t)), 1800, 6000) * np.exp(-t / 0.004)
    b = np.zeros(len(t))
    j = int(0.022 * SR)
    b[j:] = a[: len(t) - j] * 0.6
    return a + b


def whoosh(dur, lo=400, hi=5000, rise=True):
    t = tt(dur)
    n = rng.standard_normal(len(t))
    k = t / dur if rise else 1 - t / dur
    a = bp(n, lo, lo * 3) * (1 - k) + bp(n, hi / 3, hi) * k
    return a * np.sin(np.pi * np.minimum(1, t / dur)) ** 2


def ratchet(dur=0.55, n=11):
    out = np.zeros(int(SR * dur) + 2000)
    for i in range(n):
        x = (i / n) ** 0.7 * dur
        c = key() * (0.6 + 0.4 * i / n)
        j = int(x * SR)
        out[j:j + len(c)] += c
    return lp(out, 6000)


# ---------------- the groove ----------------
def groove():
    for bar in range(TOTAL_BEATS // 4):
        root, pad = CHORDS[bar % 4]
        b0 = bar * 4
        # pad: one chord per bar (sung "oo", "ah" from the result onward)
        add(music, at(b0), choir(pad, 4 * BEAT + 0.25, 'ah' if b0 >= RESULT else 'oo'), 0.55)
        for cell in (0, 2):
            for off, dur in ((0, 0.7), (0.75, 0.7), (1.5, 0.45)):
                b = b0 + cell + off
                add(music, at(b), sub(midi(root), dur * BEAT), 0.6)
        for beat in range(4):
            b = b0 + beat
            add(drums, at(b), kick(), 0.9)
            for s in range(4):
                sw = 0.035 if s % 2 else 0
                add(drums, at(b + s / 4 + sw), shaker(s == 2), 1.0, pan=0.3 if s % 2 else -0.2)
        for off in (0.75, 1.5, 2.75, 3.5):
            add(drums, at(b0 + off), rim(), 0.55, pan=-0.1)


LEAD = [  # (beat, midi, beats) from the drop: a short phrase that answers itself
    (6.5, 71, 0.5), (7.0, 76, 0.75), (7.75, 78, 0.75), (8.5, 80, 1.0), (9.75, 78, 0.5), (10.25, 76, 0.75),
    (11.5, 73, 0.5), (12.0, 76, 0.75), (12.75, 78, 0.75), (13.5, 76, 1.5),
    (15.5, 71, 0.5), (16.0, 73, 0.5), (16.5, 76, 1.0), (17.5, 75, 0.5),
    (18.5, 80, 0.5), (19.0, 83, 0.75), (19.75, 80, 0.75), (20.5, 78, 1.0), (21.75, 76, 0.5), (22.25, 78, 0.75),
]


def build():
    groove()
    for b, m, d in LEAD:
        add(music, at(b), ocarina(m, d * BEAT * 0.95), 0.32, pan=0.15)

    # ---- section shaping: hook muffled, turn silent, fact thinner ----
    def seg(b0, b1):
        return int(round(at(b0) * SR)), int(round(at(b1) * SR))
    i0, i1 = seg(HOOK, TURN)
    music[i0:i1] = lp(music[i0:i1], 650, 4) * 0.8
    drums[i0:i1] = lp(drums[i0:i1], 380, 4) * 0.7
    i0, i1 = seg(TURN, ACTION)
    music[i0:i1] *= 0
    drums[i0:i1] *= 0
    i0, i1 = seg(FACT, END)
    drums[i0:i1] = lp(drums[i0:i1], 2500) * 0.55
    # the very end: only the last chord rings
    i0 = int(round(at(31) * SR))
    music[i0:] *= np.linspace(1, 0, N - i0)[:, None] ** 2
    drums[i0:] *= np.linspace(1, 0, N - i0)[:, None] ** 3

    # ---- hook ----
    hk = [0.12, 0.5, 0.86, 1.2, 1.6, 2.0]
    for i, s in enumerate(hk):
        add(fx, s, pop(760 * 2 ** (i * 2 / 12)), 0.35, pan=-0.2 + 0.08 * i)
    add(fx, 2.08, ocarina(71, 0.26), 0.3)
    add(fx, 2.34, ocarina(68, 0.32, bend=-0.03), 0.3)

    # ---- turn ----
    t0 = at(TURN)
    add(fx, t0 + 0.02, ratchet(), 0.6)
    for i, m in enumerate((76, 80, 83, 88)):
        add(fx, t0 + 0.45 + i * 0.07, bell(m, 1.4), 0.22, pan=-0.45 + 0.3 * i)
    sw = whoosh(0.6, 300, 6000)
    add(fx, at(ACTION) - 0.6, sw * np.linspace(0.2, 1, len(sw)), 0.35)

    # ---- action ----
    t0 = at(ACTION)
    add(drums, t0, crash(), 0.9)
    cmd_len = len(',findtime Game night --length 2h')
    for k in range(cmd_len):
        add(fx, t0 + 0.2 + k * 1.0 / cmd_len + rng.uniform(-0.006, 0.006), key(), 0.35, pan=rng.uniform(-0.2, 0.2))
    add(fx, t0 + 1.4, pop(980), 0.4)
    add(fx, t0 + 1.85, bell(83, 1.0, 1.6), 0.18)
    add(fx, t0 + 1.97, bell(88, 1.2, 1.6), 0.18)

    # ---- answer ----
    t0 = at(ANSWER)
    add(fx, t0 + 0.62, click(), 0.6)
    add(fx, t0 + 0.68, whoosh(0.22, 600, 4000), 0.2)
    for k in range(8):
        add(fx, t0 + 0.88 + k * 0.4 / 8, key(), 0.32)
    for k in range(22):
        add(fx, t0 + 1.4 + k * 1.1 / 22 + rng.uniform(-0.006, 0.006), key(), 0.32)
    add(fx, t0 + 2.95, click(), 0.6)
    add(fx, t0 + 3.03, whoosh(0.2, 600, 4000, rise=False), 0.16)
    for i, m in enumerate((76, 80, 83)):
        add(fx, t0 + 3.25 + i * 0.08, bell(m, 1.0, 1.4), 0.17)

    # ---- result ----
    t0 = at(RESULT)
    for i, s in enumerate((0.45, 0.95, 1.45)):
        add(fx, t0 + s, pop(880 * 2 ** ((i * 4) / 12), 0.12), 0.38)
    sw = choir([64, 68, 71, 75, 78], 1.6, 'ah', atk=0.5)
    add(fx, t0 + 1.0, sw, 0.6)
    for i, m in enumerate((76, 80, 83, 87)):
        add(fx, t0 + 1.45 + i * 0.03, bell(m, 1.8, 2.0), 0.13)

    # ---- fact ----
    t0 = at(FACT)
    for i, (s, m) in enumerate(zip((0.5, 0.68, 0.86, 1.04), (64, 68, 71, 78))):
        add(fx, t0 + s, bell(m + 12, 1.6, 2.2), 0.17, pan=-0.3 + 0.2 * i)

    # ---- end ----
    t0 = at(END)
    add(drums, t0, crash(2.4), 0.8)
    add(fx, t0 - 0.25, whoosh(0.3, 400, 6000), 0.25)
    for i, m in enumerate((71, 73, 76, 78, 80, 83)):
        add(fx, t0 + 0.1 + i * 0.07, ocarina(m, 0.12 if i < 5 else 0.6), 0.25)
    for i, m in enumerate((52, 64, 68, 71, 75, 78)):
        add(fx, at(30) + i * 0.045, bell(m + 12, 2.6, 1.2), 0.11, pan=-0.4 + 0.16 * i)
    add(music, at(30), choir([64, 68, 71, 75, 78], at(TOTAL_BEATS) - at(30), 'ah', atk=0.2), 0.5)


def room(x, dur=0.9, mix=0.18):
    t = tt(dur)
    ir = rng.standard_normal((len(t), 2)) * np.exp(-t / 0.22)[:, None]
    ir = lp(ir, 5000)
    ir /= np.sqrt((ir ** 2).sum(axis=0))
    wet = np.stack([fftconvolve(x[:, c], ir[:, c])[: len(x)] for c in range(2)], axis=1)
    return x + wet * mix


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'sound.wav'
    build()
    mix = room(music, mix=0.22) + drums * 0.85 + room(fx, mix=0.15)
    mix = hp(mix, 30)
    mix = np.tanh(mix / (np.abs(mix).max() + 1e-9) * 1.2) * 0.85
    pcm = (mix * 32767).astype(np.int16)
    with wave.open(out, 'wb') as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print(f'{out}: {DUR:.3f}s')
