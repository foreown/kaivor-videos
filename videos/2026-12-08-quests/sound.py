#!/usr/bin/env python3
"""Original sound for the quests video (all synthesised, no samples, no music licence needed).

Usage: python3 sound.py out.wav
Then:  python3 tools/finish_audio.py silent.mp4 out.wav final.mp4

163.64 BPM (22 video frames a beat) Eb-major liquid drum & bass (Ebmaj9 - Cm9 - Abmaj9 - Bb7sus, one bar each): a
two-step break (kick on 1 and the "and" of 3, snare on 2 and 4, ghost snares, swung sixteenth hats and a shaker),
a round sine sub that slides between roots, FM electric-piano chords with a slow tremolo, a warm detuned-saw pad
and a soft bell lead, everything through a short stereo delay.
Shots in beats, as in index.html: hook 0-8, turn 8-12, action 12-22, trail 22-28, claim 28-38, fact 38-44,
end 44-52 (19.07 s).

- hook: the pad and electric piano muffled behind a low-pass, sub only, no drums, a little vinyl hiss; a soft
  message pop for each of mira's five messages, a sagging two-note bell at the end ("gets nothing for it").
- turn: a reverse swell, then the low-pass opens while the trail draws: a footstep tick every half beat and a
  rising bell line, a cloth flap and a bright bell when the flag goes up.
- action: the break drops in with a crash; key ticks while sol types, a send pop, a two-note chime for Kaivor's reply.
- trail: ten climbing pentatonic plucks as the counter runs 0 -> 50 (one per 5 messages), then a flag flap and a
  bell chord at 50/50.
- claim: send pops for the commands, a chime for the progress embed, a marker swish for the highlight, key ticks,
  and a run of coin clinks for "You collected 200 coins".
- fact: the drums go half-time; a low two-note buzz for "Spam doesn't count", one clean chime for the line under
  it and three climbing chimes for the three rows.
- end: a crash, the full break for one bar under a bell run, ending on a rolled Ebmaj9 that rings out.
"""
import sys, wave
import numpy as np
from scipy.signal import butter, sosfilt

SR = 48000
FPS = 60
BEAT = 22 / FPS
TOTAL_BEATS = 52
DUR = TOTAL_BEATS * BEAT
N = int(round(SR * DUR))
rng = np.random.default_rng(1208)

HOOK, TURN, ACTION, TRAIL, CLAIM, FACT, END = 0, 8, 12, 22, 28, 38, 44

music = np.zeros((N, 2))
drums = np.zeros((N, 2))
fx = np.zeros((N, 2))


def at(b):
    return b * BEAT


def tt(d):
    return np.arange(max(1, int(d * SR))) / SR


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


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


def env(n, atk=0.003, rel=0.05):
    e = np.ones(n)
    a = max(1, min(n, int(atk * SR)))
    r = max(1, min(n, int(rel * SR)))
    e[:a] = np.linspace(0, 1, a)
    e[-r:] *= np.linspace(1, 0, r)
    return e


# ---------- instruments ----------
def epiano(m, d, vel=1.0):
    """FM electric piano: a sine carrier, a 1:1 modulator whose index falls fast, and a bell partial."""
    t = tt(d)
    f = mtof(m)
    idx = 1.8 * vel * np.exp(-t / 0.25) + 0.25
    s = np.sin(2 * np.pi * f * t + idx * np.sin(2 * np.pi * f * t))
    s += 0.18 * np.sin(2 * np.pi * 14 * f * t) * np.exp(-t / 0.02)
    return s * np.exp(-t / 1.4) * env(len(t), 0.003, 0.08)


def chord_ep(notes, t0, d, gain, pan=0.0):
    for k, m in enumerate(notes):
        add(music, t0 + k * 0.012, epiano(m, d), gain / len(notes) * 2.2, pan=pan + 0.12 * (k - len(notes) / 2) / len(notes))


def pad(notes, d):
    t = tt(d)
    s = np.zeros_like(t)
    for m in notes:
        for det in (-0.09, 0.0, 0.08):
            f = mtof(m) * 2 ** (det / 12)
            ph = rng.uniform(0, 1)
            s += 2 * ((f * t + ph) % 1) - 1
    s = lp(s / (3 * len(notes)), 1500)
    return s * env(len(t), 0.25, 0.3)


def sub(m0, m1, d):
    """A round sine sub that glides from m0 to m1 over the first 60 ms."""
    t = tt(d)
    f0, f1 = mtof(m0), mtof(m1)
    f = f1 + (f0 - f1) * np.exp(-t / 0.02)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR)
    s = np.tanh(s * 1.4) / np.tanh(1.4)
    return s * env(len(t), 0.006, 0.05)


def bell(m, d=0.9):
    t = tt(d)
    f = mtof(m)
    s = np.sin(2 * np.pi * f * t + 0.9 * np.exp(-t / 0.3) * np.sin(2 * np.pi * 3.5 * f * t))
    return s * np.exp(-t / 0.45) * env(len(t), 0.002, 0.06)


def pluck(m, d=0.35):
    t = tt(d)
    f = mtof(m)
    s = np.sin(2 * np.pi * f * t) * np.exp(-t / 0.12) + 0.4 * np.sin(4 * np.pi * f * t) * np.exp(-t / 0.05)
    return s * env(len(t), 0.002, 0.04)


def kick(d=0.3):
    t = tt(d)
    f = 50 + 120 * np.exp(-t / 0.025)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.11) + 0.3 * hp(rng.standard_normal(len(t)), 3000) * np.exp(-t / 0.003)


def snare(d=0.22, tone=1.0):
    t = tt(d)
    n = bp(rng.standard_normal(len(t)), 1500, 9000) * np.exp(-t / 0.06)
    body = np.sin(2 * np.pi * 205 * tone * t) * np.exp(-t / 0.035)
    return n * 0.85 + body * 0.6


def hat(d=0.05, open_=False):
    t = tt(0.2 if open_ else d)
    return hp(rng.standard_normal(len(t)), 7500) * np.exp(-t / (0.06 if open_ else 0.012))


def shaker(d=0.07):
    t = tt(d)
    return bp(rng.standard_normal(len(t)), 4000, 11000) * np.sin(np.pi * t / d) ** 2


def crash(d=2.2):
    t = tt(d)
    return hp(rng.standard_normal(len(t)), 3500) * np.exp(-t / 0.7)


def swell(d=0.5):
    t = tt(d)
    return hp(rng.standard_normal(len(t)), 2500) * (t / d) ** 2.5


def pop(d=0.07, f0=950):
    t = tt(d)
    f = f0 * np.exp(-t / 0.013) + 320
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.02)


def tick():
    t = tt(0.022)
    return bp(rng.standard_normal(len(t)), 2500, 8000) * np.exp(-t / 0.004)


def step():
    t = tt(0.06)
    return lp(rng.standard_normal(len(t)), 1800) * np.exp(-t / 0.012) + 0.4 * np.sin(2 * np.pi * 120 * t) * np.exp(-t / 0.02)


def flap(d=0.25):
    """A cloth flag snapping open: band-passed noise with a flutter."""
    t = tt(d)
    flutter = 0.5 + 0.5 * np.sin(2 * np.pi * 26 * t) ** 2
    return bp(rng.standard_normal(len(t)), 600, 3500) * flutter * np.exp(-t / 0.07) * env(len(t), 0.004, 0.05)


def coin(m):
    t = tt(0.5)
    f = mtof(m)
    s = sum(np.sin(2 * np.pi * f * r * t) * np.exp(-t / (0.22 / r)) for r in (1.0, 2.41, 3.98)) / 2
    s += 0.5 * hp(rng.standard_normal(len(t)), 5000) * np.exp(-t / 0.004)
    return s * env(len(t), 0.001, 0.05)


def buzz(m, d=0.22):
    t = tt(d)
    f = mtof(m)
    s = np.sign(np.sin(2 * np.pi * f * t)) * 0.5 + np.sin(2 * np.pi * f * t)
    return lp(s, 1200) * env(len(t), 0.005, 0.06)


def swish(d=0.3):
    t = tt(d)
    out = np.zeros_like(t)
    seg = 480
    noise = rng.standard_normal(len(t))
    for i in range(0, len(t), seg):
        c = 1500 + 3500 * (i / len(t))
        out[i:i + seg] = bp(noise[i:i + seg + 200], c * 0.7, c * 1.4)[: len(out[i:i + seg])]
    return out * np.sin(np.pi * t / d) ** 0.7


# ---------- harmony ----------
# Ebmaj9 - Cm9 - Abmaj9 - Bb7sus, one bar (4 beats) each
CHORDS = [
    (39, [63, 67, 70, 74, 77]),   # Eb: Eb G Bb D F
    (36, [60, 63, 67, 70, 74]),   # Cm9: C Eb G Bb D
    (32, [60, 63, 67, 68, 70]),   # Abmaj9 voiced: C Eb G Ab Bb
    (34, [63, 65, 68, 70, 72]),   # Bb7sus: Eb F Ab Bb C
]


def chord_at(b):
    return CHORDS[(int(b) // 4) % 4]


def groove_bar(b0, full=True, half=False):
    """One bar of the two-step break starting at beat b0."""
    for half_bar in (0, 2):
        b = b0 + half_bar
        add(drums, at(b), kick(), 0.95)
        if half:
            if half_bar == 2:
                add(drums, at(b), snare(), 0.6, pan=0.05)
        else:
            add(drums, at(b + 1), snare(), 0.62, pan=0.05)
            add(drums, at(b + 1.5), kick(), 0.75)
            if full:
                add(drums, at(b + 0.75), snare(0.08, 1.1), 0.12, pan=-0.2)
                add(drums, at(b + 1.75), snare(0.08, 1.1), 0.1, pan=0.2)
    for s in range(16):
        swing = 0.035 * BEAT if s % 2 else 0
        acc = 0.16 if s % 4 == 2 else 0.08
        if full or s % 2 == 0:
            add(drums, at(b0 + s / 4) + swing, hat(), acc, pan=0.3)
        if full:
            add(drums, at(b0 + s / 4) + swing, shaker(), 0.05, pan=-0.35)
    if full:
        add(drums, at(b0 + 3.5), hat(open_=True), 0.1, pan=0.3)


def bass_bar(b0, gain=0.55):
    root, _ = chord_at(b0)
    prev, _ = chord_at(b0 - 1)
    add(music, at(b0), sub(prev + 12 if b0 > 0 else root, root + 12, BEAT * 1.4), gain)
    add(music, at(b0 + 1.5), sub(root + 12, root + 12, BEAT * 1.0), gain * 0.8)
    add(music, at(b0 + 2.5), sub(root + 12, root + 19, BEAT * 1.4), gain * 0.7)


def keys_bar(b0, gain=0.3):
    _, notes = chord_at(b0)
    chord_ep(notes, at(b0), BEAT * 2.4, gain)
    chord_ep(notes[1:4], at(b0 + 2.5), BEAT * 1.4, gain * 0.6)


def build():
    # ---------- the music bed, bar by bar ----------
    for b0 in range(0, TOTAL_BEATS - 4, 4):
        _, notes = chord_at(b0)
        add(music, at(b0), pad([m - 12 for m in notes[:3]] + notes[3:], BEAT * 4.2), 0.22)
        keys_bar(b0)
        bass_bar(b0, 0.5 if b0 >= ACTION else 0.38)

    # ---------- hook: muffled, no drums ----------
    t0 = at(HOOK)
    for k, t in enumerate((0.15, 0.55, 0.92, 1.29, 1.66)):
        add(fx, t0 + t, pop(f0=900 + 60 * k), 0.32, pan=-0.15 + 0.07 * k)
    add(fx, t0 + 2.15, bell(70, 0.7), 0.13)
    add(fx, t0 + 2.15 + BEAT, bell(67, 0.9), 0.12)
    add(fx, at(TURN) - 0.5, swell(0.5), 0.22)

    # ---------- turn ----------
    t0 = at(TURN)
    for k in range(7):
        add(fx, t0 + 0.12 + k * BEAT * 0.5, step(), 0.22, pan=-0.3 + 0.1 * k)
    for k, m in enumerate((75, 77, 79, 82)):
        add(fx, t0 + 0.12 + k * BEAT * 0.5, bell(m, 0.5), 0.08, pan=0.2)
    add(fx, t0 + 0.95, flap(), 0.4, pan=0.3)
    add(fx, t0 + 0.95, bell(87, 1.0), 0.14, pan=0.3)
    add(drums, t0 + 3 * BEAT, snare(0.12), 0.25)
    add(drums, t0 + 3.5 * BEAT, snare(0.12), 0.3)
    add(fx, at(ACTION) - 0.4, swell(0.4), 0.25)

    # ---------- drums: action to the end ----------
    for b0 in range(ACTION, END + 1, 4):
        groove_bar(b0, full=b0 != 40, half=b0 == 40)
    add(drums, at(ACTION), crash(), 0.4)

    # ---------- action ----------
    t0 = at(ACTION)
    for k in range(22):
        add(fx, t0 + 0.45 + k * 0.05, tick(), 0.1, pan=rng.uniform(-0.2, 0.2))
    add(fx, t0 + 1.65, pop(), 0.35)
    add(fx, t0 + 2.05, bell(82, 0.6), 0.14)
    add(fx, t0 + 2.05 + 0.5 * BEAT, bell(87, 0.8), 0.13)

    # ---------- trail: one pluck per 5 messages, on the eased counter ----------
    t0 = at(TRAIL)
    scale = [63, 65, 67, 70, 72, 75, 77, 79, 82, 84]
    for k in range(10):
        q = (k + 1) / 10
        tk = 0.2 + 1.3 * np.arccos(1 - 2 * q) / np.pi   # inverse of the page's ease-in-out walk
        add(fx, t0 + tk, pluck(scale[k]), 0.2, pan=-0.3 + 0.06 * k)
        add(fx, t0 + tk, step(), 0.12)
    add(fx, t0 + 1.5, flap(), 0.4, pan=0.25)
    for k, m in enumerate((75, 79, 82, 86)):
        add(fx, t0 + 1.55 + k * 0.025, bell(m, 1.2), 0.09, pan=0.25)

    # ---------- claim ----------
    t0 = at(CLAIM)
    add(fx, t0 + 0.2, pop(), 0.32)
    add(fx, t0 + 0.55, bell(79, 0.6), 0.13)
    add(fx, t0 + 0.95, swish(0.3), 0.18, pan=0.1)
    for k in range(12):
        add(fx, t0 + 1.45 + k * 0.034, tick(), 0.1, pan=rng.uniform(-0.2, 0.2))
    add(fx, t0 + 1.95, pop(), 0.35)
    for k, m in enumerate((91, 94, 96, 99, 98, 103)):
        add(fx, t0 + 2.3 + k * 0.07, coin(m), 0.11, pan=-0.4 + 0.16 * k)

    # ---------- fact: half-time drums for the bar under it ----------
    t0 = at(FACT)
    add(fx, t0 + 0.08, buzz(46, 0.16), 0.2)
    add(fx, t0 + 0.26, buzz(45, 0.26), 0.2)
    add(fx, t0 + 0.45, bell(82, 0.8), 0.14)
    for k, m in enumerate((75, 79, 82)):
        add(fx, t0 + 0.8 + k * 0.2, bell(m + 12, 0.5), 0.09, pan=-0.2 + 0.2 * k)

    # ---------- end ----------
    t0 = at(END)
    add(drums, t0, crash(2.6), 0.45)
    add(fx, t0 - 0.35, swell(0.35), 0.2)
    for k, m in enumerate((70, 74, 75, 77, 79, 82, 86, 87)):
        add(fx, t0 + 0.1 + k * 0.5 * BEAT, bell(m, 0.7), 0.1, pan=-0.3 + 0.08 * k)
    tf = at(END + 4)
    for k, m in enumerate((39, 51, 58, 62, 65, 67, 70, 74)):
        add(music, tf + k * 0.045, epiano(m, at(TOTAL_BEATS) - tf + 0.3, 0.7), 0.16, pan=-0.35 + 0.1 * k)
    add(music, tf, pad([51, 58, 62, 67, 70], at(TOTAL_BEATS) - tf), 0.24)
    add(music, tf, sub(39, 39, at(TOTAL_BEATS) - tf), 0.45)
    add(drums, tf, kick(), 0.8)
    add(drums, tf, crash(2.0), 0.3)


def delay(x, secs, fb=0.35, mix=0.25):
    d = int(secs * SR)
    y = x.copy()
    for k in range(1, 5):
        g = mix * fb ** (k - 1)
        sh = d * k
        if sh >= len(x):
            break
        y[sh:, 0] += x[:-sh, 1 if k % 2 else 0] * g
        y[sh:, 1] += x[:-sh, 0 if k % 2 else 1] * g
    return y


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'sound.wav'
    build()
    # the hook is heard muffled: low-pass the bed up to the turn, opening across it
    cut = int(at(TURN) * SR)
    opened = int(at(TURN + 2.5) * SR)
    muff = lp(music, 650, 2)
    w = np.ones(N)
    w[:cut] = 0
    w[cut:opened] = np.linspace(0, 1, opened - cut)
    music = muff * (1 - w)[:, None] + music * w[:, None]
    hiss = hp(rng.standard_normal((N, 2)), 4000) * 0.012
    hiss[cut:] *= np.linspace(1, 0, N - cut)[:, None] ** 4
    mix = delay(music, BEAT * 0.75, 0.35, 0.2) + drums * 0.85 + delay(fx, BEAT * 0.5, 0.3, 0.18) + hiss
    mix = hp(mix, 28)
    fade = int(0.3 * SR)
    mix[-fade:] *= np.linspace(1, 0, fade)[:, None] ** 2
    mix = np.tanh(mix / (np.abs(mix).max() + 1e-9) * 1.3) * 0.85
    pcm = (mix * 32767).astype(np.int16)
    with wave.open(out, 'wb') as wv:
        wv.setnchannels(2)
        wv.setsampwidth(2)
        wv.setframerate(SR)
        wv.writeframes(pcm.tobytes())
    print(f'{out}: {DUR:.3f}s ({N} samples)')
