"""Builds the walkthrough deck: one or more slides per topic (package, tokenizer, base weights,
notebook cells 1-8, LoRA parameters, training parameters, dataset-size caveat) plus a recap."""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "Qwen_LoRA_Finetune_Walkthrough.pptx"

NAVY = RGBColor(0x1F, 0x2A, 0x44)
BLUE = RGBColor(0x00, 0x78, 0xD4)
GREY = RGBColor(0x44, 0x44, 0x44)

SLIDES = [
    {
        "title": "Fine-tuning Qwen2.5-0.5B for Azure AI Q&A",
        "subtitle": "A walkthrough of the notebook, cell by cell, with LoRA explained",
        "bullets": [
            "Base model: Qwen/Qwen2.5-0.5B (Base, not Instruct)",
            "Method: LoRA adapters trained with TRL SFTTrainer",
            "Runs on a free Colab T4 GPU in about 10 to 20 minutes",
            "Deliverable: a small adapter, not a full model copy",
        ],
    },
    {
        "title": "The big picture",
        "bullets": [
            "Data (azure_qa.jsonl) -> tokenizer -> frozen base model + LoRA adapter -> trainer",
            "Only the small adapter learns; the base model stays fixed",
            "Output: adapter_model.safetensors + adapter_config.json",
            "Evaluation: same questions answered by base and tuned models",
        ],
    },
    {
        "title": "The qwen_lora_ft folder",
        "bullets": [
            "A code library the notebook calls; the notebook is only the control panel",
            "config.py: every fixed value in one place (model, r, alpha, learning rate, epochs)",
            "dataset.py: reads and checks the JSONL, drops bad rows, splits train/eval",
            "training.py: builds LoRA config, training config and trainer; checks versions and GPU",
            "export.py: verifies the saved adapter files and settings",
            "inference.py: formats questions, generates answers, holds the 5 eval questions",
        ],
    },
    {
        "title": "The tokenizer and chat template",
        "bullets": [
            "Models read integer IDs, not text; the tokenizer splits text into tokens and maps each to an ID",
            "Example: 'Azure AI Foundry' becomes a short list of numbers",
            "Chat template wraps each message with role markers such as <|im_start|>user ... <|im_end|>",
            "The base model was not trained on chat roles; the template shows it where questions and answers begin",
            "Cell 3 asserts the template exists before training",
        ],
    },
    {
        "title": "What are the base weights?",
        "bullets": [
            "About 500 million numbers of Qwen2.5-0.5B, learned by Alibaba before you start",
            "They hold general language knowledge",
            "In this project they are frozen: no gradient updates reach them",
            "LoRA leaves them untouched and adds small trainable pieces beside them",
        ],
    },
    {
        "title": "Cell 1: Setup and safety checks",
        "bullets": [
            "Installs pinned versions: transformers 5.23.0, trl 1.18.1, peft 0.22.0, datasets 5.2.0, accelerate 1.16.0",
            "Keeps Colab's own torch; reinstalling it wastes time",
            "Checks the uploaded qwen_lora_ft folder is present",
            "Fails fast on version drift or when no GPU is found",
            "Picks bf16 on newer GPUs, fp16 on the T4",
        ],
    },
    {
        "title": "Cell 2: Data validation and split",
        "bullets": [
            "Reads azure_qa.jsonl: one chat conversation per line",
            "Checks roles, alternating user/assistant turns, non-empty text, final message = assistant",
            "Drops rows longer than max_length 1024 tokens",
            "Prints every rejected row with its line number",
            "Splits 90% train / 10% eval with seed 42 (same split every run)",
        ],
    },
    {
        "title": "Cell 3: Load the base model",
        "bullets": [
            "Loads the tokenizer and Qwen2.5-0.5B weights from Hugging Face",
            "Asserts the tokenizer has a chat template",
            "Loads in fp16 on the T4 (bf16 on newer GPUs)",
            "Base weights stay frozen; LoRA will not overwrite them",
        ],
    },
    {
        "title": "Cell 4: LoRA rank (r) and alpha",
        "bullets": [
            "r = 16 (rank): width of the two thin grids A and B in each layer",
            "A squeezes the input to 16 numbers; B stretches them back to full size",
            "Rank caps the nudge at 16 independent directions per layer",
            "Higher r = more capacity and a bigger file; 16 is a standard start",
            "lora_alpha = 32: scales the nudge by alpha / r = 2",
            "Keeping alpha = 2 x r is the usual convention, so it rarely needs tuning",
        ],
    },
    {
        "title": "Cell 4: Projections, dropout, bias, task type",
        "bullets": [
            "target_modules: the 7 linear layers in each transformer block where LoRA attaches",
            "Attention: q_proj, k_proj, v_proj, o_proj decide which earlier tokens matter",
            "MLP: gate_proj, up_proj, down_proj hold much of the stored knowledge",
            "Targeting all 7 gives the most capacity; attention-only gives a smaller file",
            "lora_dropout = 0.05: 5% of adapter inputs are zeroed in training to reduce memorizing",
            "bias = none: bias terms stay frozen; task_type = CAUSAL_LM: next-token prediction",
        ],
    },
    {
        "title": "Cell 5: Epochs, batch size, accumulation",
        "bullets": [
            "Epoch: one full pass over the training examples; 3 epochs = 3 passes",
            "More epochs fit the data more closely and risk memorizing it",
            "per_device_train_batch_size = 4: examples processed at once",
            "gradient_accumulation_steps = 4: gradients summed over 4 batches before one update",
            "Effective batch = 4 x 4 = 16 without needing memory for 16 at once",
        ],
    },
    {
        "title": "Cell 5: Learning rate, cosine schedule, warmup",
        "bullets": [
            "Learning rate 2e-4: step size per update; LoRA tolerates larger steps than full fine-tuning (about 1e-5)",
            "Too high: loss jumps around. Too low: nothing changes",
            "Cosine schedule: rate starts at peak, then falls smoothly toward zero",
            "Big steps early find the direction; small steps late settle in",
            "Warmup (5% of steps): rate climbs from zero first, avoiding unstable early updates",
            "Spec said warmup_ratio=0.05; pinned transformers 5.23.0 needs warmup_steps, so the code converts it",
        ],
    },
    {
        "title": "Cell 5: Gradient checkpointing and precision",
        "bullets": [
            "Normally every intermediate activation is stored for the backward pass, using lots of GPU memory",
            "Gradient checkpointing stores only some and recomputes the rest during backward",
            "Cost: roughly 20 to 30% more compute time, in exchange for fitting the T4's 16 GB",
            "fp16 stores numbers in 16-bit floats to save memory and time; T4 has no native bf16",
            "A FutureWarning about renaming this flag is harmless on the pinned stack",
        ],
    },
    {
        "title": "Cell 5: Logging, evaluation, saving, smoke test",
        "bullets": [
            "Logs every 5 steps: loss, learning rate, token accuracy",
            "Evaluates on the 10% split and saves a checkpoint after each epoch",
            "If Colab disconnects, at most one epoch is lost",
            "SMOKE_TEST = True caps the run at 5 steps on 20 examples to prove the pipeline",
        ],
    },
    {
        "title": "Cell 6: Save the adapter",
        "bullets": [
            "trainer.save_model writes the adapter to Google Drive",
            "adapter_model.safetensors: the learned A and B weights",
            "adapter_config.json: the LoRA settings (r, alpha, targets)",
            "The script checks both files exist and are non-empty",
            "Prints the measured size, replacing the spec's ~35 MB estimate",
            "Compares adapter_config.json with the expected hyperparameters",
        ],
    },
    {
        "title": "Cell 7: Evaluate base vs tuned",
        "bullets": [
            "Asserts none of the 5 fixed evaluation questions appear in the training data",
            "Loads the base model, then attaches the adapter with PeftModel.from_pretrained",
            "Answers the same questions with both models, side by side",
            "Prints eval_loss per epoch from the training log",
            "Read the answers as qualitative evidence; eval_loss is the number",
        ],
    },
    {
        "title": "Cell 8: Export",
        "bullets": [
            "Zips the adapter folder for download",
            "Merging into the base (merge_and_unload) is optional",
            "A merged model is a standalone copy of about 1 GB",
            "The adapter alone is the small, portable deliverable",
        ],
    },
    {
        "title": "Caveat: the dataset is small",
        "bullets": [
            "31 examples -> about 27 for training -> about 2 optimizer steps per epoch, about 6 in total",
            "Warmup is about 1 step; the adapter will learn only a little",
            "Pipeline is correct; visible answer changes need roughly 100 to 300 examples",
            "More data is a better fix than more epochs",
        ],
    },
    {
        "title": "Recap: how the whole fine-tune works",
        "bullets": [
            "Base model is frozen; LoRA adds two small grids (A and B) beside each layer",
            "Training changes only A and B, on your Azure Q&A conversations",
            "Save A and B as the adapter; load base + adapter to answer questions",
            "Check: loss falls, tuned answers follow your Azure style, eval questions stay unseen",
        ],
    },
]


def add_title_bar(slide, text):
    box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(1.0))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(30)
    p.font.bold = True
    p.font.color.rgb = NAVY


def add_bullets(slide, bullets, top=Inches(1.5)):
    box = slide.shapes.add_textbox(Inches(0.7), top, Inches(11.9), Inches(5.3))
    tf = box.text_frame
    tf.word_wrap = True
    for i, text in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = "\u2022 " + text
        p.font.size = Pt(18)
        p.font.color.rgb = GREY
        p.space_after = Pt(12)


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    total = len(SLIDES)

    for idx, spec in enumerate(SLIDES):
        slide = prs.slides.add_slide(blank)
        add_title_bar(slide, spec["title"])
        if "subtitle" in spec:
            sub = slide.shapes.add_textbox(Inches(0.5), Inches(1.2), Inches(12.3), Inches(0.6))
            sub.text_frame.text = spec["subtitle"]
            sub.text_frame.paragraphs[0].font.size = Pt(20)
            sub.text_frame.paragraphs[0].font.color.rgb = BLUE
            add_bullets(slide, spec["bullets"], top=Inches(2.2))
        else:
            add_bullets(slide, spec["bullets"])
        footer = slide.shapes.add_textbox(Inches(0.5), Inches(6.95), Inches(12.3), Inches(0.4))
        footer.text_frame.text = f"{idx + 1} / {total}  |  SPEC.md sections 3-9"
        footer.text_frame.paragraphs[0].font.size = Pt(11)
        footer.text_frame.paragraphs[0].font.color.rgb = BLUE

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
