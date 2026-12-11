#!/usr/bin/env python3
"""Original sound for the kaivor-ask video (all synthesised, no samples, no music licence needed).

Usage: python3 sound.py out.wav
Then:  python3 tools/finish_audio.py silent.mp4 out.wav final.mp4

171.43 BPM (21 video frames a beat) D-major two-tone ska (D - Bm - G - A, one bar each): a Karplus-Strong guitar
skanking every off-beat, a drawbar organ "bubble" on the off-beat sixteenths, a walking plucked bass on the beat, a
tight kit (kick on 1 and 3, rimshot snare on 2 and 4, eighth hats with an open hat into each bar), and a synthesised
horn section (detuned brass, trumpet and trombone an octave apart) for the stabs and the end-card riff.
Shots in beats, as in index.html: hook 0-8, turn 8-12, action 12-28, result 28-38, fact 38-47, end 47-58 (20.30 s).

- hook: the band muffled in the next room (low-passed, no hats), a message pop per message, a two-note glockenspiel
  "question?" for each of juno's three questions (rising, rising, then falling and quieter), a woodblock knock as the
  counter goes 2 and 3, and a sagging trombone slide with a felt thud on "Nobody answered."
- turn: a card-drawer slide and a wooden thunk as the index card comes up, a rising glockenspiel run for the "?",
  a horn "ba-dap" and a snare fill into the action.
- action: the full band comes in; key ticks while juno types, a send pop, a two-chord horn stab for Kaivor's reply,
  a bright glock ping when the rank answer is marked.
- result: pops for the three messages, a happy two-note horn for "oh it's just ,rank", the glock question for teo,
  a little horn ta-da for "ask kaivor lol".
- fact: a full-band horn hit on the cut, a card flick and a rising organ note for each of the four question cards.
- end: the horn riff over the groove, ending on a rolled D6/9 with the organ, ringing out to the end.
"""
import sys, wave
import numpy as np
from scipy.signal import butter, sosfilt

SR = 48000
FPS = 60
BEAT = 21 / FPS
TOTAL_BEATS = 58
DUR = TOTAL_BEATS * BEAT
N = int(round(SR * DUR))
rng = np.random.default_rng(1211)

HOOK, TURN, ACTION, RESULT, FACT, END = 0, 8, 12, 28, 38, 47
L = np.zeros(N)
R = np.zeros(N)
ML = np.zeros(N)   # the hook bus, muffled at the end
MR = np.zeros(N)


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


def add(sig, t0, gain=1.0, pan=0.0, bus='main'):
    i = int(round(t0 * SR))
    if i >= N:
        return
    if i < 0:
        sig = sig[-i:]
        i = 0
    sig = sig[: N - i]
    lg = np.cos((pan + 1) * np.pi / 4) * gain
    rg = np.sin((pan + 1) * np.pi / 4) * gain
    a, b = (L, R) if bus == 'main' else (ML, MR)
    a[i:i + len(sig)] += sig * lg
    b[i:i + len(sig)] += sig * rg


def bt(b):
    return b * BEAT


# ---------------------------------------------------------------- instruments
def ks(f, d, damp=0.996, bright=0.5):
    """Karplus-Strong plucked string."""
    n = int(d * SR)
    period = max(2, int(round(SR / f)))
    buf = rng.uniform(-1, 1, period)
    buf = lp(buf, min(SR * 0.45, 2000 + 9000 * bright))
    out = np.zeros(n)
    for i in range(n):
        j = i % period
        out[i] = buf[j]
        buf[j] = damp * 0.5 * (buf[j] + buf[(j + 1) % period])
    return out


def skank(notes, vel=1.0):
    """A short, choked off-beat guitar chord: strings strummed fast downwards, muted after ~90 ms."""
    d = 0.16
    s = np.zeros(int(d * SR))
    for k, n in enumerate(notes):
        st = ks(midi(n), d, 0.993, 0.8)
        off = int(k * 0.004 * SR)
        s[off:] += st[: len(s) - off]
    t = tt(d)[: len(s)]
    env = np.clip((0.11 - t) / 0.05, 0, 1)
    return hp(s, 400) * env * vel / len(notes) * 2.2


def organ(notes, d, vel=1.0):
    """Drawbar organ (8', 4', 2 2/3', 2') with a fast key click."""
    t = tt(d + 0.02)
    s = np.zeros_like(t)
    for n in notes:
        f = midi(n)
        for mult, amp in ((1, 1.0), (2, 0.7), (3, 0.45), (4, 0.3)):
            s += amp * np.sin(2 * np.pi * f * mult * t)
    s += 0.3 * hp(rng.standard_normal(len(t)), 2000) * np.exp(-t * 400)  # key click
    env = np.clip(t / 0.003, 0, 1) * np.clip((d + 0.02 - t) / 0.02, 0, 1)
    return s * env * vel / (2.4 * len(notes))


def bass(n, d, vel=1.0):
    t = tt(d + 0.03)
    f = midi(n)
    s = np.sin(2 * np.pi * f * t) + 0.35 * lp(np.sign(np.sin(2 * np.pi * f * t)), 700)
    env = np.clip(t / 0.006, 0, 1) * np.exp(-t * 3.5) * np.clip((d + 0.03 - t) / 0.04, 0, 1)
    return s * env * vel


def kick(vel=1.0):
    t = tt(0.3)
    f = 50 + 110 * np.exp(-t * 32)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 12) * vel


def snare(vel=1.0):
    t = tt(0.22)
    body = np.sin(2 * np.pi * 210 * t) * np.exp(-t * 34) + 0.5 * np.sin(2 * np.pi * 330 * t) * np.exp(-t * 40)
    nz = bp(rng.standard_normal(len(t)), 1500, 8000) * np.exp(-t * 20)
    crack = np.sin(2 * np.pi * 1900 * t) * np.exp(-t * 120)   # rimshot
    return (0.55 * body + 0.7 * nz + 0.4 * crack) * vel


def hat(vel=1.0, d=0.04):
    t = tt(d + 0.02)
    return hp(rng.standard_normal(len(t)), 7500) * np.exp(-t * (3.0 / d)) * vel


def brass(n, d, vel=1.0, scoop=True, fall=0.0):
    """Synth brass: three detuned saws, a filter that opens with the attack, a little scoop up into the note."""
    t = tt(d + 0.08)
    f = midi(n) * (1 - (0.03 * np.exp(-t * 30) if scoop else 0)) * (1 - fall * np.clip((t - d * 0.4) / (d * 0.6), 0, 1))
    s = np.zeros_like(t)
    for det in (0.995, 1.0, 1.006):
        ph = np.cumsum(f * det) / SR
        s += 2 * (ph % 1) - 1
    cut = 900 + 3200 * np.exp(-t * 7) * vel
    # time-varying low-pass, done in blocks
    out = np.zeros_like(s)
    blk = 1024
    for i in range(0, len(s), blk):
        c = float(np.mean(cut[i:i + blk]))
        out[i:i + blk] = lp(s[max(0, i - 256):i + blk], min(c, SR * 0.45))[-len(s[i:i + blk]):]
    env = np.clip(t / 0.025, 0, 1) * np.clip((d + 0.08 - t) / 0.08, 0, 1) * (0.85 + 0.15 * np.exp(-t * 8))
    return out * env * vel / 3


def horns(n, d, t0, vel=0.6, pan=0.0, fall=0.0, bus='main'):
    """Trumpet on top, trombone an octave below."""
    add(brass(n, d, vel, fall=fall), t0, 1.0, pan - 0.15, bus)
    add(brass(n - 12, d, vel * 0.8, fall=fall), t0 + 0.006, 1.0, pan + 0.15, bus)


def bell(n, d=1.0, vel=1.0):
    t = tt(d)
    f = midi(n)
    s = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t * 6) + 0.15 * np.sin(2 * np.pi * f * 5.4 * t) * np.exp(-t * 10)
    return s * np.exp(-t * 3.2) * np.clip(t / 0.002, 0, 1) * vel


def pop(f=900, vel=1.0):
    t = tt(0.09)
    fr = f * (1 + 0.8 * np.exp(-t * 60))
    return np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-t * 45) * vel


def tick(vel=1.0):
    t = tt(0.025)
    return hp(rng.standard_normal(len(t)), 3000) * np.exp(-t * 300) * vel


def woodblock(f=1100, vel=1.0):
    t = tt(0.12)
    return (np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * f * 2.3 * t)) * np.exp(-t * 55) * vel


def thud(vel=1.0):
    t = tt(0.5)
    f = 65 * (1 + 1.4 * np.exp(-t * 22))
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 7) * vel


def drawer(d=0.3, vel=1.0):
    """A wooden card drawer sliding: rising band-passed noise with a little rumble."""
    t = tt(d)
    nz = rng.standard_normal(len(t))
    s = bp(nz, 300, 2500) * (0.3 + 0.7 * t / d) + 0.4 * lp(nz, 180)
    return s * np.clip(t / 0.03, 0, 1) * np.clip((d - t) / 0.05, 0, 1) * vel


def flick(vel=1.0):
    """A card flicked down onto a pile: a short paper slap."""
    t = tt(0.1)
    return bp(rng.standard_normal(len(t)), 900, 6000) * np.exp(-t * 60) * vel


# ---------------------------------------------------------------- the band
# D - Bm - G - A, roots and a walking line per bar
BARS = [
    ([62, 66, 69, 74], [50, 54, 57, 54]),   # D
    ([62, 66, 71, 74], [47, 50, 54, 50]),   # Bm
    ([62, 67, 71, 74], [43, 47, 50, 52]),   # G
    ([61, 64, 69, 73], [45, 49, 52, 49]),   # A
]

for beat in range(TOTAL_BEATS):
    t0 = bt(beat)
    bar, pos = divmod(beat, 4)
    chord, walk = BARS[bar % 4]
    hook = beat < TURN
    turn = TURN <= beat < ACTION
    end_ring = beat >= END + 8
    bus = 'muff' if hook else 'main'
    off = t0 + BEAT / 2
    if end_ring:
        continue
    # guitar skank on every off-beat, organ bubble on the off-beat sixteenths
    if not turn:
        add(skank(chord, 0.9), off, 0.8, -0.35, bus)
        add(organ([n - 12 for n in chord[1:]], BEAT * 0.18, 0.7), off, 0.55, 0.35, bus)
        add(organ([n - 12 for n in chord[1:]], BEAT * 0.14, 0.5), off + BEAT / 4, 0.45, 0.35, bus)
    # walking bass on the beat
    if not turn:
        add(bass(walk[pos], BEAT * 0.85, 0.9), t0, 0.95, 0, bus)
    # drums
    if turn:
        continue
    if pos in (0, 2):
        add(kick(1.0 if not hook else 0.55), t0, 1.0, 0, bus)
    if pos in (1, 3):
        add(snare(0.85 if not hook else 0.6), t0, 0.7, 0.05, bus)
    if not hook:
        add(hat(0.45), t0, 0.5, 0.3)
        add(hat(0.3), off, 0.45, 0.3)
        if pos == 3:
            add(hat(0.35, 0.16), off, 0.45, 0.3)   # open hat into the next bar

# muffle the hook: the band in the next room
L += lp(ML, 700, 4) * 0.95
R += lp(MR, 700, 4) * 0.95

# ---------------------------------------------------------------- the hook
msg_times = [0.05, bt(1), bt(2), bt(3), bt(4.25), bt(5.5)]
for k, m in enumerate(msg_times):
    add(pop(820 + 60 * k, 0.6), m, 0.6, -0.2 + 0.08 * k)
# juno's question, three times: rising, rising, then falling and quieter
for (m, a, b, v) in [(0.05, 81, 83, 0.5), (bt(3), 81, 83, 0.45), (bt(5.5), 83, 79, 0.35)]:
    add(bell(a, 0.5, v), m + 0.02, 0.5, 0.25)
    add(bell(b, 0.8, v), m + 0.02 + BEAT / 2, 0.5, 0.25)
add(woodblock(1050, 0.8), bt(3), 0.5, -0.2)    # counter 2
add(woodblock(1250, 0.8), bt(5.5), 0.5, -0.2)  # counter 3
# "Nobody answered.": a sagging trombone slide and a felt thud
add(brass(57, bt(1.3), 0.55, scoop=False, fall=0.11), bt(6.5), 0.7, 0.1)
add(thud(0.9), bt(6.5), 0.8)

# ---------------------------------------------------------------- the turn: the card comes up
t = bt(TURN)
horns(74, BEAT * 0.4, t, 0.7)
horns(78, BEAT * 0.9, t + BEAT * 0.5, 0.7)
add(drawer(0.32, 0.6), t + 0.02, 0.6, -0.1)
add(woodblock(520, 1.0), t + 0.36, 0.7)
for k, n in enumerate([74, 78, 81, 86, 90]):
    add(bell(n, 0.9, 0.35), t + 0.42 + k * 0.07, 0.45, -0.3 + k * 0.15)
# snare fill into the action
for k in range(6):
    add(snare(0.45 + 0.08 * k), t + bt(3) + k * BEAT / 6, 0.6, -0.1 + 0.04 * k)
add(kick(1.0), t + bt(3.5), 0.9)

# ---------------------------------------------------------------- the action
t = bt(ACTION)
ASK = 32
for k in range(ASK):
    if k % 2 == 0:
        add(tick(0.6 + 0.2 * rng.random()), t + bt(0.5) + k * (bt(2.5) / ASK), 0.5, rng.uniform(-0.3, 0.3))
add(pop(700, 0.8), t + bt(3.25), 0.7)
# Kaivor's reply: two horn stabs (A then D) and a bell
horns(73, BEAT * 0.35, t + bt(4.25), 0.65)
horns(74, BEAT * 0.8, t + bt(4.75), 0.7)
add(bell(86, 1.0, 0.35), t + bt(4.25), 0.4, 0.3)
# the rank answer is marked
add(bell(90, 1.2, 0.45), t + bt(8), 0.5, -0.25)
add(bell(93, 1.2, 0.3), t + bt(8) + 0.06, 0.4, 0.25)

# ---------------------------------------------------------------- the result
t = bt(RESULT)
add(pop(950, 0.7), t + bt(1), 0.6, -0.15)
horns(78, BEAT * 0.4, t + bt(1), 0.55)
horns(81, BEAT * 0.8, t + bt(1.5), 0.55)
add(pop(1000, 0.7), t + bt(3.5), 0.6, 0.15)
add(bell(81, 0.5, 0.35), t + bt(3.5) + 0.02, 0.45, 0.25)
add(bell(83, 0.8, 0.35), t + bt(4), 0.45, 0.25)
add(pop(1080, 0.7), t + bt(6), 0.6, -0.1)
for k, n in enumerate([74, 78, 81]):
    horns(n, BEAT * (0.35 if k < 2 else 1.2), t + bt(6.5) + k * BEAT / 2, 0.55)

# ---------------------------------------------------------------- the fact
t = bt(FACT)
horns(74, BEAT * 1.0, t, 0.75)
horns(78, BEAT * 1.0, t, 0.5, pan=0.2)
for k in range(4):
    a = t + bt(1 + k)
    add(flick(0.8), a, 0.6, -0.2 + 0.13 * k)
    add(organ([69 + [0, 2, 4, 5][k]], BEAT * 0.6, 0.6), a + 0.01, 0.5, 0.2)
add(bell(86, 1.0, 0.3), t + bt(5.5), 0.4, 0.2)

# ---------------------------------------------------------------- the end card
t = bt(END)
RIFF = [(0, 74, 0.4), (0.5, 76, 0.4), (1, 78, 0.9), (2, 81, 0.4), (2.5, 78, 0.4), (3, 76, 0.9),
        (4, 74, 0.4), (4.5, 71, 0.4), (5, 74, 0.4), (5.5, 76, 0.4), (6, 73, 0.9), (7, 76, 0.4), (7.5, 73, 0.4)]
for (b, n, d) in RIFF:
    horns(n, BEAT * d, t + bt(b), 0.5)
# final chord on beat 8 of the end card: a rolled D6/9 with organ and horns, ringing out
fin = t + bt(8)
for k, n in enumerate([50, 57, 62, 66, 71, 76]):
    add(ks(midi(n), 2.0, 0.9995, 0.6) * 0.45, fin + k * 0.03, 0.6, -0.4 + k * 0.16)
add(organ([62, 66, 69, 71, 76], bt(3), 0.8), fin, 0.6, 0.2)
add(bass(38, bt(3), 0.9), fin, 0.9)
add(kick(1.0), fin, 0.9)
horns(78, bt(2.6), fin, 0.55)
add(bell(90, 2.0, 0.3), fin + 0.05, 0.4, 0.3)

# ---------------------------------------------------------------- mix out
mix = np.stack([L, R], axis=1)
fade = np.ones(N)
fl = int(0.5 * SR)
fade[-fl:] = np.linspace(1, 0, fl) ** 1.5
fade[: int(0.005 * SR)] = np.linspace(0, 1, int(0.005 * SR))
mix *= fade[:, None]
mix /= np.max(np.abs(mix)) * 1.12
out = sys.argv[1] if len(sys.argv) > 1 else 'sound.wav'
with wave.open(out, 'wb') as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((mix * 32767).astype('<i2').tobytes())
print(f'{out}: {N / SR:.3f} s')
