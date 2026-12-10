#!/usr/bin/env python3
"""Original sound for the access-explain video (all synthesised, no samples, no music licence needed).

Usage: python3 sound.py out.wav
Then:  python3 tools/finish_audio.py silent.mp4 out.wav final.mp4

87.80 BPM (41 video frames a beat) A-flat-major neo-soul (Abmaj9 - Cm7 - Fm9 - Dbmaj9, one bar each): a tremolo
FM Rhodes playing lazy, slightly late chords, a round sine bass that slides into each root, a laid-back swung kit
(soft kick, rim-and-snare on 2 and 4, swung sixteenth hats, finger snaps), a soft detuned "ooh" pad under every bar, and a breathy filtered-noise "flute" for
the tune. Shots in beats, as in index.html: hook 0-5, turn 5-7, action 7-13, reveal 13-18, fix 18-23, fact 23-26,
end 26-31 (21.18 s).

- hook: the band heard through a wall (low-passed, no drums but a soft kick), three message pops, a mouse click on
  the locked message bar and a low two-note "nope" buzz.
- turn: a key sliding into a lock (ratchet clicks), a heavy clack as it turns, a rising bell as the keyhole fills.
- action: the full groove comes in; key ticks while teo types, a send pop, a two-note chime for Kaivor's reply.
- reveal: two soft rising ticks for "@everyone" and "role Member", a deep thud and a minor stab for the overwrite,
  a falling Rhodes phrase for "An old Muted role."
- fix: key ticks, a send pop, a lock clicking open with a bright chord for "Removed", two pops for mira.
- fact: the full groove with snaps and a rising flute run.
- end: a rolled Abmaj9 on the Rhodes with a flute phrase that rings out to the end.
"""
import sys, wave
import numpy as np
from scipy.signal import butter, sosfilt

SR = 48000
FPS = 60
BEAT = 41 / FPS
TOTAL_BEATS = 31
DUR = TOTAL_BEATS * BEAT
N = int(round(SR * DUR))
rng = np.random.default_rng(1210)

HOOK, TURN, ACTION, REVEAL, FIX, FACT, END = 0, 5, 7, 13, 18, 23, 26
L = np.zeros(N)
R = np.zeros(N)
# a separate bus for the band in the hook, so it can be muffled
ML = np.zeros(N)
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
def rhodes(n, d, vel=1.0):
    """FM electric piano: a sine carrier with a decaying 1:1 modulator (the bark) and a soft bell partial."""
    t = tt(d + 0.6)
    f = midi(n)
    idx = 2.2 * np.exp(-t * 6) + 0.25
    s = np.sin(2 * np.pi * f * t + idx * np.sin(2 * np.pi * f * t))
    s += 0.18 * np.sin(2 * np.pi * f * 14 * t) * np.exp(-t * 30)  # tine
    env = np.exp(-t * 1.6) * np.clip(t / 0.004, 0, 1) * np.clip((d + 0.6 - t) / 0.6, 0, 1)
    return s * env * vel


def chord(notes, t0, d, vel=0.5, roll=0.018, bus='main'):
    for k, n in enumerate(notes):
        sig = rhodes(n, d, vel / np.sqrt(len(notes)))
        # tremolo, panned left/right like a stage piano
        tr = np.sin(2 * np.pi * 4.6 * tt(len(sig) / SR))
        add(sig * (1 + 0.35 * tr), t0 + k * roll, 1.0, -0.35, bus)
        add(sig * (1 - 0.35 * tr), t0 + k * roll, 1.0, 0.35, bus)


def bass(n, d, vel=1.0, slide_from=None):
    t = tt(d + 0.05)
    f0 = midi(n)
    if slide_from is not None:
        f = f0 * 2 ** ((slide_from - n) / 12 * np.exp(-t * 18))
    else:
        f = np.full_like(t, f0)
    ph = np.cumsum(f) / SR
    s = np.sin(2 * np.pi * ph) + 0.25 * np.sin(4 * np.pi * ph) * np.exp(-t * 6)
    env = np.clip(t / 0.01, 0, 1) * np.clip((d + 0.05 - t) / 0.06, 0, 1) * (0.75 + 0.25 * np.exp(-t * 4))
    return s * env * vel


def kick(vel=1.0):
    t = tt(0.4)
    f = 48 + 90 * np.exp(-t * 28)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9) * vel


def snare(vel=1.0):
    t = tt(0.3)
    body = np.sin(2 * np.pi * 190 * t) * np.exp(-t * 30)
    nz = bp(rng.standard_normal(len(t)), 1200, 7000) * np.exp(-t * 16)
    return (0.5 * body + 0.7 * nz) * vel


def rim(vel=1.0):
    t = tt(0.06)
    return (np.sin(2 * np.pi * 1700 * t) + 0.5 * np.sin(2 * np.pi * 820 * t)) * np.exp(-t * 90) * vel


def hat(vel=1.0, d=0.05):
    t = tt(d + 0.02)
    return hp(rng.standard_normal(len(t)), 8000) * np.exp(-t * (60 / d * 0.05)) * vel


def snap(vel=1.0):
    t = tt(0.12)
    return bp(rng.standard_normal(len(t)), 1800, 5200) * np.exp(-t * 55) * vel


def flute(n, d, vel=1.0, bend=0.0):
    """Breathy flute: a sine with a little second harmonic, vibrato, and band-passed breath noise."""
    t = tt(d + 0.12)
    f = midi(n) * (1 + bend * np.clip(t / max(d, 1e-3), 0, 1)) * (1 + 0.006 * np.sin(2 * np.pi * 5.5 * t) * np.clip(t / 0.25, 0, 1))
    ph = np.cumsum(f) / SR
    s = np.sin(2 * np.pi * ph) + 0.12 * np.sin(4 * np.pi * ph)
    breath = bp(rng.standard_normal(len(t)), midi(n) * 0.8, midi(n) * 3) * 0.25
    env = np.clip(t / 0.06, 0, 1) * np.clip((d + 0.12 - t) / 0.12, 0, 1)
    return (s + breath) * env * vel


def pop(f=900, vel=1.0):
    t = tt(0.09)
    fr = f * (1 + 0.8 * np.exp(-t * 60))
    return np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-t * 45) * vel


def tick(vel=1.0):
    t = tt(0.025)
    return hp(rng.standard_normal(len(t)), 3000) * np.exp(-t * 300) * vel


def bell(n, d=1.2, vel=1.0):
    t = tt(d)
    f = midi(n)
    s = np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t * 5) + 0.2 * np.sin(2 * np.pi * f * 5.4 * t) * np.exp(-t * 9)
    return s * np.exp(-t * 3) * np.clip(t / 0.002, 0, 1) * vel


def clack(vel=1.0):
    t = tt(0.18)
    body = np.sin(2 * np.pi * 310 * t) * np.exp(-t * 40) + 0.6 * np.sin(2 * np.pi * 1230 * t) * np.exp(-t * 70)
    nz = bp(rng.standard_normal(len(t)), 800, 5000) * np.exp(-t * 60)
    return (body + nz) * vel


def buzz(n, d, vel=1.0):
    t = tt(d)
    f = midi(n)
    s = np.sign(np.sin(2 * np.pi * f * t)) * 0.6 + np.sin(2 * np.pi * f * t)
    return lp(s, 900) * np.clip(t / 0.01, 0, 1) * np.clip((d - t) / 0.04, 0, 1) * vel


def thud(vel=1.0):
    t = tt(0.6)
    f = 70 * (1 + 1.5 * np.exp(-t * 20))
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 6) * vel


# ---------------------------------------------------------------- the groove
# Abmaj9 - Cm7 - Fm9 - Dbmaj9 (voicings around middle C), roots for the bass
CHORDS = [
    ([56, 60, 63, 67, 70], 44),   # Abmaj9: Ab C Eb G Bb
    ([55, 58, 63, 67, 70], 48),   # Cm7 (G Bb Eb G Bb over C)
    ([56, 60, 63, 67, 68], 41),   # Fm9: Ab C Eb G Ab
    ([56, 60, 65, 68, 72], 49),   # Dbmaj9: Ab C F Ab C
]
SW = 0.09 * BEAT  # swing / laziness of the off-beats

for beat in range(TOTAL_BEATS):
    t0 = bt(beat)
    bar, pos = divmod(beat, 4)
    notes, root = CHORDS[bar % 4]
    hook = beat < TURN
    turn = TURN <= beat < ACTION
    bus = 'muff' if hook else 'main'
    # Rhodes: on 1 (a little late) and a push on the "and" of 2
    if pos == 0 and not turn:
        chord(notes, t0 + 0.02, BEAT * 1.4, 0.55, bus=bus)
    if pos == 1 and not turn:
        chord(notes[1:], t0 + BEAT / 2 + SW, BEAT * 0.9, 0.38, bus=bus)
    # bass: root on 1, a fifth or octave on the "and" of 3, sliding into the next bar
    if not turn:
        if pos == 0:
            add(bass(root - 12 + 12, BEAT * 1.6, 0.9, slide_from=root - 10 + 12), t0, 0.9, 0, bus)
        if pos == 2:
            add(bass(root + 7, BEAT * 0.6, 0.6), t0 + BEAT / 2 + SW, 0.8, 0, bus)
        if pos == 3:
            add(bass(root + 12, BEAT * 0.4, 0.45), t0 + BEAT / 2 + SW, 0.8, 0, bus)
    # drums
    if hook:
        if pos in (0, 2):
            add(kick(0.6), t0, 0.9, 0, 'muff')
        continue
    if turn:
        continue
    if pos == 0:
        add(kick(1.0), t0, 1.0)
    if pos == 2:
        add(kick(0.8), t0 + BEAT / 2 + SW, 0.9)
        add(kick(0.7), t0, 0.8)
    if pos in (1, 3):
        add(snare(0.8), t0 + 0.012, 0.75)
        add(rim(0.5), t0 + 0.006, 0.4, -0.2)
        if beat >= FACT or beat >= REVEAL:
            add(snap(0.9), t0 + 0.02, 0.5, 0.45)
    for k in range(4):  # swung sixteenth hats
        off = k * BEAT / 4 + (SW * 0.6 if k % 2 else 0)
        add(hat(0.32 if k % 2 else 0.5, 0.04 if k != 2 else 0.09), t0 + off, 0.55, 0.3)

# a soft "ooh" pad under every bar so the groove never drops out between chords
def pad(notes, d, vel=1.0):
    t = tt(d + 0.3)
    s = np.zeros_like(t)
    for n in notes:
        for det in (0.997, 1.0, 1.004):
            s += np.sin(2 * np.pi * midi(n) * det * t + rng.uniform(0, 6.28))
    s = bp(s, 300, 1400)
    env = np.clip(t / 0.35, 0, 1) * np.clip((d + 0.3 - t) / 0.45, 0, 1)
    return s * env * vel / (3 * len(notes))


for bar in range((TOTAL_BEATS + 3) // 4):
    b0 = bar * 4
    notes, root = CHORDS[bar % 4]
    if b0 >= END:
        continue
    for k, n in enumerate(notes[:4]):
        sig = pad([n], bt(4) + 0.1, 0.55)
        add(sig, bt(b0) - 0.05, 1.0, -0.5 + k * 0.33, 'muff' if b0 < TURN else 'main')

# muffle the hook bus: "through the wall"
mfL, mfR = lp(ML, 650, 4), lp(MR, 650, 4)
L += mfL * 0.9
R += mfR * 0.9

# ---------------------------------------------------------------- the hook
add(pop(820, 0.7), 0.15, 0.7, -0.2)
add(pop(900, 0.7), bt(1.5), 0.7, 0.1)
add(pop(980, 0.7), bt(2.5), 0.7, 0.2)
add(tick(1.4), bt(3.5), 0.9)           # mouse click on the locked bar
add(buzz(50, 0.16, 0.8), bt(3.5) + 0.04, 0.55)
add(buzz(46, 0.30, 0.8), bt(3.5) + 0.24, 0.55)

# ---------------------------------------------------------------- the turn: key into the lock
t = bt(TURN)
for k in range(6):
    add(tick(0.9 - k * 0.08), t + 0.03 + k * 0.035, 0.8, -0.1 + k * 0.04)
add(clack(1.0), t + 0.33, 0.9)
for k, n in enumerate([68, 72, 75, 79]):
    add(bell(n, 1.4, 0.45), t + 0.38 + k * 0.12, 0.5, -0.3 + k * 0.2)
chord([56, 60, 63, 67, 70], t + 0.36, BEAT * 1.4, 0.4)

# ---------------------------------------------------------------- the action
t = bt(ACTION)
EXPLAIN = 26
for k in range(EXPLAIN):
    if k % 2 == 0:
        add(tick(0.6 + 0.2 * rng.random()), t + bt(0.5) + k * (bt(1.5) / EXPLAIN), 0.5, rng.uniform(-0.3, 0.3))
add(pop(700, 0.8), t + bt(2.25), 0.7)
add(bell(75, 1.0, 0.5), t + bt(3), 0.5, -0.2)
add(bell(80, 1.2, 0.5), t + bt(3) + 0.12, 0.5, 0.2)

# ---------------------------------------------------------------- the reveal
t = bt(REVEAL)
add(bell(72, 0.6, 0.35), t + bt(0.5), 0.5, -0.3)
add(bell(75, 0.6, 0.35), t + bt(1), 0.5, 0.3)
add(thud(1.0), t + bt(2), 0.9)
chord([53, 56, 60, 63], t + bt(2), BEAT * 0.8, 0.5, roll=0.0)   # Fm stab
for k, n in enumerate([79, 77, 75, 72]):
    add(rhodes(n, 0.3, 0.3), t + bt(3) + k * BEAT / 2, 0.5, 0.25)

# ---------------------------------------------------------------- the fix
t = bt(FIX)
REMOVE = 24
for k in range(REMOVE):
    if k % 2 == 0:
        add(tick(0.6 + 0.2 * rng.random()), t + bt(0.25) + k * (bt(1.0) / REMOVE), 0.5, rng.uniform(-0.3, 0.3))
add(pop(700, 0.8), t + bt(1.4), 0.7)
add(clack(0.7), t + bt(2), 0.6)                     # the lock clicks open
for k, n in enumerate([68, 72, 75, 80]):
    add(bell(n, 1.2, 0.4), t + bt(2) + 0.05 + k * 0.06, 0.5, -0.3 + k * 0.2)
add(pop(950, 0.8), t + bt(3), 0.7, -0.15)
add(pop(1060, 0.8), t + bt(3.75), 0.7, 0.15)
add(flute(80, BEAT * 0.5, 0.35), t + bt(3), 0.5, 0.2)
add(flute(84, BEAT * 0.9, 0.35), t + bt(3.5), 0.5, 0.2)

# ---------------------------------------------------------------- the fact: a rising flute run
t = bt(FACT)
for k, n in enumerate([75, 77, 79, 80, 82, 84]):
    add(flute(n, BEAT * 0.45, 0.33), t + bt(0.5) + k * BEAT / 3, 0.5, 0.15)

# ---------------------------------------------------------------- the end card
t = bt(END)
chord([44, 56, 60, 63, 67, 70, 75], t + 0.02, BEAT * 5, 0.75, roll=0.05)
add(bass(44, BEAT * 4.5, 0.9), t, 0.9)
for (b, n, d) in [(1, 84, 0.5), (1.5, 82, 0.5), (2, 79, 0.5), (2.5, 80, 1.6)]:
    add(flute(n, BEAT * d, 0.33), t + bt(b), 0.5, 0.15)
add(bell(87, 2.0, 0.3), t + bt(2.5), 0.4, 0.3)

# ---------------------------------------------------------------- mix out
mix = np.stack([L, R], axis=1)
fade = np.ones(N)
fl = int(0.6 * SR)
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
