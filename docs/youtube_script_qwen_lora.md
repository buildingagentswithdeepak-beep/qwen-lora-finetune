# YouTube Script: I Fine-Tuned a 0.5B Model on 31 Examples. Here Is What Happened.

VIDEO: Fine-tuning Qwen2.5-0.5B with LoRA on Azure AI Q&A
TARGET LENGTH: 8.5 min (about 1,250 words at 150 wpm)
FORMAT: Tutorial with an evidence-led reveal
THUMBNAIL PROMISE TO PAY OFF: "Base vs tuned, same question, real output"

Production note: all on-screen outputs are quoted from the cell 7 run, unedited. Do not show
any tuned answer as "correct". The honest result is the point.

---

## HOOK (0:00-0:30, about 75 words)

Formula: Story Drop (mid-scene, highest-stakes moment)

[VISUAL: 0:00 - Colab, cell 7 output scrolling. The same question, two answers, both full of junk.]

Opening line: "Here are two answers to the same question. One came from a model I trained on
my own data. Can you tell which one?"

Payoff tease: "By the end you'll know how LoRA fine-tuning works, cell by cell, and why
my first result looked like a failure."

[PATTERN INTERRUPT at 0:20: GRAPHIC - split screen, labels BASE and TUNED]

---

## BEAT 1 (0:30-2:00, about 225 words): The setup

Mini-hook: "A base model is a generalist. Our job is to teach it one narrow skill."

Delivery: The base model is Qwen2.5-0.5B. About 500 million numbers, learned before you
ever touch it. We don't retrain those numbers. We freeze them.

Delivery (cont.): The adapter is the only thing we train. It is small. In our run it is
measured in the notebook, not guessed. The notebook is split into eight cells, and I'll
walk through each one.

[B-ROLL: Qwen model card page, then Colab notebook, scrolled to cell 1]

Bridge: "The first thing the notebook does is refuse to run on the wrong versions."

---

## BEAT 2 (2:00-3:30, about 225 words): Setup and data

Mini-hook: "Most fine-tuning failures happen before training starts."

Delivery: Cell 1 pins five library versions and checks for a GPU. If the versions drift,
it stops. On the free Colab T4 it picks fp16 precision.

[PATTERN INTERRUPT at 2:10: GRAPHIC - 'pinned versions' list on screen]

Delivery (cont.): Cell 2 reads the training file, one conversation per line. Each line is
checked: roles in order, user then assistant, final message from the assistant, no empty
text. Bad rows are printed with their line numbers. Then the data is split 90 percent for
training and 10 percent for evaluation.

[GRAPHIC: JSONL row, with the messages array highlighted]

Bridge: "Here is the part that surprised me most: how much data we actually had."

---

## BEAT 3 (3:30-5:15, about 250 words): LoRA, the core idea

Mini-hook: "LoRA changes a huge model by adding two tiny grids beside each layer."

Delivery: Cell 4 sets the LoRA config. The rank, r equals 16, is the width of the two thin
grids. Grid A squeezes the input down to 16 numbers. Grid B stretches them back to full
size. Their product is the nudge added to the frozen layer.

[GRAPHIC: big square grid, then two thin grids A and B, product arrow]

Delivery (cont.): Alpha is 32, which scales the nudge by alpha over r, so 2 here. The
dropout of 0.05 randomly zeroes 5 percent of inputs during training, to discourage
memorizing. And the adapter attaches to seven projections: four in attention, three in
the feed-forward layers, where much of the stored knowledge lives.

[PATTERN INTERRUPT at 4:30: rhetorical question on screen - "Why not just change the big grid?"]

Bridge: "Once the nudge is in place, the question is how fast to move it."

---

## BEAT 4 (5:15-6:45, about 225 words): Training, the midpoint re-engagement

Mini-hook: "Training is three numbers: how many passes, how big a step, and how fast."

Delivery: Cell 5 runs three epochs. Each epoch is one full pass over the training data.
Effective batch size is 16. The learning rate is 2e-4, a large step, which is normal for
LoRA because only the small grids move. The schedule rises briefly for warmup, then
decays along a cosine curve.

Delivery (cont.): Gradient checkpointing trades some compute time for memory, so the job
fits on a 16 GB T4.

[B-ROLL: training log scrolling, loss column highlighted]

Midpoint re-engagement: "But here's the thing. Look at the loss."

Delivery (cont.): It fell from 4.44 to 3.21 across three epochs. Training worked. What
it does not tell you is whether the answers got better.

Bridge: "So I ran the comparison. Cell 6 saves the adapter. Cell 7 is where it gets
uncomfortable."

---

## BEAT 5 (6:45-7:45, about 150 words): The evidence

Mini-hook: "Same question. Two models. Here is the result."

[VISUAL: cell 7 output, Q3 highlighted]

Delivery: The question was: "What does an Azure AI Search index store?"

Base answer: "Azure AI Search index stores the following information:" then the same
word repeated dozens of times. It never gives the list.

Tuned answer: "Azure AI Search index stores the search results, including the search
query..." That sentence is wrong. An index stores documents, and the closest training row
says so. The tuned model copied the phrasing and attached the wrong content.

[PATTERN INTERRUPT at 7:10: GRAPHIC - 'Verdict: both wrong' card]

Delivery (cont.): Across all five evaluation questions, I found no single answer where the
tuned model is clearly better. Both models also produce junk tokens. That points to the
precision setting and to too few training steps, which is about six optimizer steps on 27
examples.

Bridge: "The fix is not magic. It is three concrete changes, and you can check them."

---

## PAYOFF (7:45-8:30, about 150 words)

Takeaway recap:
- Freeze the big model, train two tiny grids. (Beat 3)
- Check your data before you train. (Beat 2)
- Watch the loss and the answers, not just the loss. (Beat 4 and 5)

Bonus insight not in the hook: "A fine-tune that lowers loss can still make answers worse.
Always compare base and tuned on the same questions, on the same machine, with the stop
token set. That one check caught a bug in my own comparison cell, where both columns came
from the same model."

[PATTERN INTERRUPT at 8:00: GRAPHIC - "Bug found: base and tuned were one object"]

Specific CTA: "The notebook and the 31-example seed file are in the description. Run cell 7
yourself and tell me in the comments which answer you think is better."

Outro: "If you want the next video, it is the fix: fp32 precision, a stop token, and a
dataset of a few hundred examples. We will see if the answers change."

---

## Editor checklist

- Word budget check at 150 wpm: hook 75, beats about 1,075, payoff about 150. Total about 1,300.
- Pattern interrupts flagged at 0:20, 2:10, 4:30, 7:10, 8:00. Spacing stays within 90 to 120 seconds
  except the 2:10 to 4:30 gap, which needs one more interrupt around 3:20 if you keep the long beat.
- Every quoted output on screen must be the unedited cell 7 text.
- Do not claim a fix is working until the new run shows it.
