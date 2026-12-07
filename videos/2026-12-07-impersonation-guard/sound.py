#!/usr/bin/env python3
"""Original sound for the impersonation guard video (all synthesised, no samples, no music licence needed).

Usage: python3 sound.py out.wav
Then:  python3 tools/finish_audio.py silent.mp4 out.wav final.mp4

156.52 BPM (23 video frames a beat) E-minor spy surf (Em - C - Am - B7, one bar each): a fast surf beat (kick on 1
and 3, snare on 2 and 4, eighth-note ride, floor-tom fills), a picked bass walking root - fifth - octave, a twangy
Karplus-Strong lead guitar tremolo-picking the melody, a vibrato combo-organ playing off-beat chords, all through a
synthesised spring reverb (a decaying chirp train, the "drip" of a spring tank).
Shots in beats, as in index.html: hook 0-6, spot 6-11, turn 11-14, action 14-25, result 25-35, fact 35-42,
end 42-50 (19.17 s).

- hook: just bass, rim clicks and a low chromatic spy line (E - F - F# - G) on the guitar, low-passed; an incoming
  DM blip for each of the fake mira's three messages, a send pop for teo's "oh ok, one sec" with a low two-note
  sag on the guitar.
- spot: the guitar tremolo-picks a sus E under the cards; a red-pen scratch for each of the three circles and a
  soft ink tick on "spot 3 differences".
- turn: everything stops for a spring-tank crash and a falling guitar glissando, a pen scratch for the circle
  around "spots the fake", and a reverse swell into the drop.
- action: the full surf groove drops in with a crash; send pops for the commands, key ticks while sol types,
  a two-note check chime for each of Kaivor's three replies.
- result: a two-tone alert chime when the report lands, then a pen scratch for each circle, the second one
  answered by a guitar "busted" bend.
- fact: drums thin to kick and ride; a pen scratch around the Cyrillic i, two climbing chimes for the two lines.
- end: a crash and a tremolo run up the E-minor scale as the logo lands, ending on a rolled Em(add9) that rings
  out through the spring.
"""
import sys, wave
import numpy as np
from scipy.signal import butter, sosfilt, lfilter, fftconvolve

SR = 48000
FPS = 60
BEAT = 23 / FPS
TOTAL_BEATS = 50
DUR = TOTAL_BEATS * BEAT
N = int(round(SR * DUR))
rng = np.random.default_rng(1207)

HOOK, SPOT, TURN, ACTION, RESULT, FACT, END = 0, 6, 11, 14, 25, 35, 42

music = np.zeros((N, 2))
drums = np.zeros((N, 2))
fx = np.zeros((N, 2))


def at(b):
    return b * BEAT


def tt(d):
    return np.arange(int(d * SR)) / SR


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def add(buf, t0, sig, gain=1.0, pan=0.0):
    i = int(round(t0 * SR))
    if i >= N or i + len(sig) <= 0:
        return
    if sig.ndim == 1:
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
    a = max(1, int(atk * SR))
    r = max(1, min(n, int(rel * SR)))
    e[:a] = np.linspace(0, 1, a)
    e[-r:] *= np.linspace(1, 0, r)
    return e


# ---------- instruments ----------
def pluck(m, d, bright=0.6, decay=0.996):
    """Karplus-Strong string via a comb IIR, with a pick-position comb and a soft twang."""
    f = mtof(m)
    L = max(2, int(round(SR / f)))
    n = int(d * SR)
    burst = rng.uniform(-1, 1, L)
    burst = lp(burst, 2000 + 7000 * bright, 1)
    x = np.zeros(n)
    x[:L] = burst
    a = np.zeros(L + 2)
    a[0] = 1
    a[L] = -decay / 2
    a[L + 1] = -decay / 2
    y = lfilter([1.0], a, x)
    k = max(1, L // 7)
    y = y - 0.5 * np.concatenate([np.zeros(k), y[:-k]])
    y = np.tanh(y * 1.6) / 1.6
    return y * env(n, 0.001, 0.03)


def bass(m, d):
    t = tt(d)
    f = mtof(m)
    s = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(4 * np.pi * f * t) + 0.12 * np.sign(np.sin(2 * np.pi * f * t))
    s = lp(s, 900)
    return s * np.exp(-t / 0.35) * env(len(t), 0.004, 0.03)


def organ(notes, d):
    t = tt(d)
    vib = 1 + 0.006 * np.sin(2 * np.pi * 6.2 * t)
    s = np.zeros_like(t)
    for m in notes:
        ph = np.cumsum(2 * np.pi * mtof(m) * vib / SR)
        s += 0.6 * np.sign(np.sin(ph)) * 0.5 + 0.4 * np.sin(2 * ph)
    s = lp(s / len(notes), 2600)
    return s * env(len(t), 0.006, 0.04)


def kick(d=0.32):
    t = tt(d)
    f = 48 + 90 * np.exp(-t / 0.03)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.12)


def snare(d=0.2):
    t = tt(d)
    n = bp(rng.standard_normal(len(t)), 1200, 7000) * np.exp(-t / 0.055)
    body = np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.04)
    return n * 0.9 + body * 0.5


def ride(d=0.35):
    t = tt(d)
    n = hp(rng.standard_normal(len(t)), 6000) * np.exp(-t / 0.09)
    ping = sum(np.sin(2 * np.pi * f * t) for f in (3150, 4720, 6010)) / 3 * np.exp(-t / 0.15)
    return n * 0.5 + ping * 0.25


def tom(m=45, d=0.3):
    t = tt(d)
    f = mtof(m) * (1 + 0.4 * np.exp(-t / 0.02))
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.12)


def rim(d=0.05):
    t = tt(d)
    return bp(rng.standard_normal(len(t)), 1800, 5000) * np.exp(-t / 0.008) + np.sin(2 * np.pi * 1700 * t) * np.exp(-t / 0.01) * 0.6


def crash(d=2.0):
    t = tt(d)
    return hp(rng.standard_normal(len(t)), 4000) * np.exp(-t / 0.6)


def chime(m, d=0.6):
    t = tt(d)
    f = mtof(m)
    s = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * 2.76 * f * t) * np.exp(-t / 0.08)
    return s * np.exp(-t / 0.25) * env(len(t), 0.002, 0.05)


def blip(f0, f1, d=0.09):
    t = tt(d)
    f = f0 + (f1 - f0) * t / d
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * env(len(t), 0.002, 0.04) * np.exp(-t / 0.05)


def pop(d=0.06):
    t = tt(d)
    f = 900 * np.exp(-t / 0.012) + 300
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.018)


def tick():
    t = tt(0.025)
    return bp(rng.standard_normal(len(t)), 2500, 8000) * np.exp(-t / 0.004)


def scratch(d=0.3):
    """A felt pen drawn round in a loop: band-passed noise whose band sweeps with the stroke."""
    t = tt(d)
    n = rng.standard_normal(len(t))
    out = np.zeros_like(t)
    seg = 480
    for i in range(0, len(t), seg):
        c = 2600 + 1400 * np.sin(2 * np.pi * (i / SR) / d * 1.1)
        out[i:i + seg] = bp(n[i:i + seg + 200], c * 0.6, c * 1.5)[:len(out[i:i + seg])]
    shape = np.sin(np.pi * np.clip(t / d, 0, 1)) ** 0.6
    return out * shape * 0.8


def swell(d=0.6):
    t = tt(d)
    n = bp(rng.standard_normal(len(t)), 300, 6000)
    return n * (t / d) ** 2.5


def spring_ir(d=2.2):
    t = tt(d)
    ir = rng.standard_normal(len(t)) * np.exp(-t / 0.55)
    ir = bp(ir, 250, 4500)
    # the spring "drip": a falling chirp repeating every 37 ms
    period = 0.037
    ph = (t % period) / period
    chirp = np.sin(2 * np.pi * (2600 - 1800 * ph) * (t % period)) * np.exp(-ph * 6)
    ir = ir + 0.6 * chirp * np.exp(-t / 0.45)
    ir[: int(0.012 * SR)] = 0
    return ir / np.sqrt((ir ** 2).sum())


def spring(x, mix):
    ir = spring_ir()
    wet = np.stack([fftconvolve(x[:, c], np.roll(ir, 37 * c))[: len(x)] for c in range(2)], axis=1)
    return x + wet * mix


# ---------- arrangement ----------
CHORDS = [(40, [52, 55, 59, 64]), (36, [48, 52, 55, 60]), (45, [57, 60, 64, 69]), (47, [51, 54, 57, 59, 63])]


def groove(b0, b1, full=True, thin=False):
    for b in range(b0, b1):
        bar, beat = divmod(b - ACTION, 4) if b >= ACTION else divmod(b, 4)
        root, ch = CHORDS[bar % 4]
        t0 = at(b)
        if beat in (0, 2):
            add(drums, t0, kick(), 0.9)
        if beat in (1, 3) and not thin:
            add(drums, t0, snare(), 0.55)
        for e in (0, 0.5):
            add(drums, t0 + e * BEAT, ride(), 0.18 if e == 0 else 0.11, pan=0.3)
        # bass: root, fifth, octave, fifth in eighths
        for k, iv in enumerate((0, 7, 12, 7) if beat % 2 == 0 else (0, 12)):
            step = 0.5 if beat % 2 == 0 else 1.0
            if k * step < 1:
                add(music, t0 + k * step * BEAT, bass(root + iv, step * BEAT * 0.95), 0.45)
        if full:
            add(music, t0 + 0.5 * BEAT, organ([n + 12 for n in ch[:3]], BEAT * 0.4), 0.16, pan=-0.35)
        if full and beat == 3 and bar % 4 == 3:
            for k, m in enumerate((47, 45, 43, 40)):
                add(drums, t0 + k * 0.25 * BEAT, tom(m), 0.4, pan=0.2 - 0.15 * k)


def tremolo(m, t0, d, gain=0.22, pan=0.15, rate=4):
    step = BEAT / rate
    k = 0
    while k * step < d:
        add(music, t0 + k * step, pluck(m, step * 1.6, bright=0.7), gain * (1 if k % 2 == 0 else 0.8), pan)
        k += 1


LEAD = [  # (beat offset in the 4-bar phrase, midi, length in beats): a spy-surf line over Em - C - Am - B7
    (0, 64, 1), (1, 67, 0.5), (1.5, 66, 0.5), (2, 64, 1), (3, 71, 1),
    (4, 72, 1.5), (5.5, 71, 0.5), (6, 67, 2),
    (8, 69, 1), (9, 72, 0.5), (9.5, 71, 0.5), (10, 69, 1), (11, 64, 1),
    (12, 66, 1), (13, 63, 1), (14, 66, 1), (15, 71, 1),
]


def build():
    # ---- hook: muffled tension ----
    hook = np.zeros((N, 2))
    for b in range(HOOK, SPOT):
        t0 = at(b)
        add(hook, t0, bass(40, BEAT * 0.9), 0.5)
        add(hook, t0 + 0.5 * BEAT, rim(), 0.25, pan=0.2)
        if b % 2 == 1:
            add(hook, t0, rim(), 0.18, pan=-0.2)
    for k, m in enumerate((52, 53, 54, 55, 54, 53)):
        add(hook, at(k), pluck(m, BEAT * 1.2, bright=0.4), 0.3, pan=-0.1)
    global music
    music += lp(hook, 1400)
    t0 = at(HOOK)
    for k, s in enumerate((0.12, 0.5, 0.9)):
        add(fx, t0 + s, blip(880 + 60 * k, 1320 + 60 * k), 0.3, pan=-0.15)
        add(fx, t0 + s + 0.07, blip(1320 + 60 * k, 1760 + 60 * k, 0.07), 0.2, pan=-0.15)
    add(fx, t0 + 1.5, pop(), 0.45, pan=0.15)
    add(music, t0 + 1.62, pluck(59, 0.35, 0.5), 0.25)
    add(music, t0 + 1.84, pluck(58, 0.6, 0.4), 0.25)

    # ---- spot: tremolo sus E ----
    for b in range(SPOT, TURN):
        add(music, at(b), bass(40, BEAT * 0.9), 0.45)
        add(drums, at(b), kick(), 0.5)
        add(drums, at(b) + 0.5 * BEAT, rim(), 0.2, pan=0.25)
    tremolo(64, at(SPOT), at(TURN) - at(SPOT) - 0.05, 0.15)
    tremolo(69, at(SPOT + 2), at(TURN) - at(SPOT + 2) - 0.05, 0.1, pan=-0.2)
    t0 = at(SPOT)
    for k in range(3):
        add(fx, t0 + 0.62 + k * 0.26, scratch(0.26), 0.5, pan=0.25)
    add(fx, t0 + 1.4, chime(88, 0.4), 0.12, pan=0.1)

    # ---- turn: spring crash, gliss, reverse swell ----
    t0 = at(TURN)
    t = tt(0.9)
    drip = np.zeros(len(t))
    drip[0] = 1
    add(fx, t0, kick(0.4), 0.7)
    add(fx, t0, bp(rng.standard_normal(len(t)), 200, 3000) * np.exp(-t / 0.05), 0.6)
    for k in range(14):
        add(music, t0 + 0.02 + k * 0.03, pluck(76 - k * 2, 0.15, 0.8), 0.18 * (1 - k / 18), pan=0.2)
    add(fx, t0 + 0.42, scratch(0.4), 0.5, pan=-0.1)
    add(fx, at(ACTION) - 0.6, swell(0.6), 0.25)

    # ---- action: the groove ----
    groove(ACTION, FACT)
    for ph in (ACTION, ACTION + 16):
        for off, m, ln in LEAD:
            b = ph + off
            if b >= FACT:
                continue
            tremolo(m, at(b), min(ln, FACT - b) * BEAT - 0.02, 0.17, pan=0.18)
    add(drums, at(ACTION), crash(2.0), 0.5)
    t0 = at(ACTION)
    add(fx, t0 + 0.15, pop(), 0.4, pan=0.1)
    for s in (0.5, 2.35):
        add(fx, t0 + s, chime(84), 0.17)
        add(fx, t0 + s + 0.08, chime(91), 0.13)
    n = 17
    for k in range(n):
        add(fx, t0 + 0.85 + k * (0.9 / n) + rng.uniform(-0.01, 0.01), tick(), 0.25, pan=rng.uniform(-0.3, 0.3))
    add(fx, t0 + 1.9, pop(), 0.4, pan=0.1)

    # ---- result ----
    t0 = at(RESULT)
    add(fx, t0 + 0.4, chime(83, 0.8), 0.22)
    add(fx, t0 + 0.58, chime(79, 0.9), 0.22)
    add(fx, t0 + 1.3, scratch(0.3), 0.5, pan=0.2)
    add(fx, t0 + 1.85, scratch(0.3), 0.5, pan=0.2)
    # "busted" bend: a plucked B bent down a whole step
    tb = tt(0.7)
    f = mtof(71) * (1 - 0.11 * np.clip((tb - 0.12) / 0.3, 0, 1))
    bend = np.tanh(2 * np.sin(2 * np.pi * np.cumsum(f) / SR)) * np.exp(-tb / 0.35) * env(len(tb), 0.002, 0.05)
    add(music, t0 + 2.15, lp(bend, 3500), 0.18, pan=0.2)

    # ---- fact: thin ----
    groove(FACT, END, full=True, thin=True)
    tremolo(64, at(FACT), 2 * BEAT, 0.1)
    t0 = at(FACT)
    add(fx, t0 + 0.75, scratch(0.3), 0.5, pan=0.2)
    add(fx, t0 + 1.25, chime(83), 0.16)
    add(fx, t0 + 1.47, chime(88), 0.16)

    # ---- end ----
    t0 = at(END)
    add(drums, t0, crash(2.5), 0.55)
    add(drums, t0, kick(), 0.9)
    add(fx, t0 - 0.35, swell(0.35), 0.2)
    run = (64, 66, 67, 69, 71, 74, 76)
    for k, m in enumerate(run):
        tremolo(m, t0 + k * 0.5 * BEAT, 0.5 * BEAT, 0.16, pan=0.15)
    for b in range(END, END + 3):
        add(music, at(b), bass(40 if b < END + 2 else 47, BEAT * 0.9), 0.45)
        add(drums, at(b) + 0.5 * BEAT, ride(), 0.12, pan=0.3)
    tf = at(END + 3)
    for k, m in enumerate((40, 47, 52, 55, 59, 66, 71)):
        add(music, tf + k * 0.04, pluck(m, at(TOTAL_BEATS) - tf, bright=0.6, decay=0.9993), 0.2, pan=-0.3 + 0.1 * k)
    add(music, tf, organ([52, 55, 59, 66], at(TOTAL_BEATS) - tf), 0.12)
    add(drums, tf, kick(), 0.8)
    add(drums, tf, crash(2.2), 0.35)


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'sound.wav'
    build()
    mix = spring(music, 0.35) + drums * 0.8 + spring(fx, 0.12)
    mix = hp(mix, 30)
    fade = int(0.25 * SR)
    mix[-fade:] *= np.linspace(1, 0, fade)[:, None] ** 2
    mix = np.tanh(mix / (np.abs(mix).max() + 1e-9) * 1.3) * 0.85
    pcm = (mix * 32767).astype(np.int16)
    with wave.open(out, 'wb') as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print(f'{out}: {DUR:.3f}s ({N} samples)')
