// Builds the ICAIBDAQS paper in WRFER's template layout (A4, Times New Roman, 1-in margins,
// single-column title block, two-column body, Roman-numbered bold headings).
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, AlignmentType, SectionType, Footer,
  PageNumber, Table, TableRow, TableCell, WidthType, BorderStyle, LevelFormat, TabStopType,
} = require("docx");

const FONT = "Times New Roman";
const FIG = process.argv[2]; // folder with the two PNGs
const OUT = process.argv[3];

// --- tiny inline markup: **bold**, *italic*, ^{sup}, _{sub}
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|\^\{[^}]+\}|_\{[^}]+\})/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, ...base }));
    else if (t.startsWith("*")) out.push(new TextRun({ text: t.slice(1, -1), italics: true, font: FONT, ...base }));
    else if (t.startsWith("^")) out.push(new TextRun({ text: t.slice(2, -1), superScript: true, font: FONT, ...base }));
    else out.push(new TextRun({ text: t.slice(2, -1), subScript: true, font: FONT, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, ...base }));
  return out;
}
const SZ = { body: 20, small: 18, tiny: 16, title: 28 };
const P = (text, opts = {}) => new Paragraph({
  alignment: opts.align || AlignmentType.JUSTIFIED,
  spacing: { after: opts.after ?? 0, before: opts.before ?? 0, line: 240 },
  indent: opts.indent,
  keepNext: opts.keepNext,
  children: runs(text, { size: opts.size || SZ.body, bold: opts.bold }),
});
const BODY = (text) => P(text, { indent: { firstLine: 284 } });
const HEAD = (text) => new Paragraph({
  numbering: { reference: "heads", level: 0 },
  spacing: { before: 200, after: 100, line: 240 }, keepNext: true,
  children: [new TextRun({ text, bold: true, font: FONT, size: SZ.body })],
});
const HEAD_UN = (text) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 200, after: 100, line: 240 }, keepNext: true,
  children: [new TextRun({ text, bold: true, font: FONT, size: SZ.body })],
});
const SUB = (text) => new Paragraph({
  spacing: { before: 120, after: 60, line: 240 }, keepNext: true,
  children: [new TextRun({ text, italics: true, font: FONT, size: SZ.body })],
});
const BULLET = (text) => new Paragraph({
  numbering: { reference: "bullets", level: 0 }, alignment: AlignmentType.JUSTIFIED,
  spacing: { after: 0, line: 240 }, children: runs(text, { size: SZ.body }),
});
const ENUM = (text) => new Paragraph({
  numbering: { reference: "contrib", level: 0 }, alignment: AlignmentType.JUSTIFIED,
  spacing: { after: 0, line: 240 }, children: runs(text, { size: SZ.body }),
});
// Equation line: centred text with a right-aligned number (column width ~ 2.89 in = 4162 twips)
const EQ = (text, num) => new Paragraph({
  tabStops: [{ type: TabStopType.CENTER, position: 2081 }, { type: TabStopType.RIGHT, position: 4160 }],
  spacing: { before: 60, after: 60, line: 240 },
  children: [new TextRun({ text: "\t", font: FONT, size: SZ.body }), ...runs(text, { size: SZ.body }),
             new TextRun({ text: `\t(${num})`, font: FONT, size: SZ.body })],
});
function image(file, widthIn) {
  const buf = fs.readFileSync(`${FIG}/${file}`);
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const wpx = Math.round(widthIn * 96);
  return new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
    children: [new ImageRun({ type: "png", data: buf, transformation: { width: wpx, height: Math.round(wpx * h / w) },
      altText: { title: file, description: file, name: file } })],
  });
}
const CAPTION = (label, lead, rest) => new Paragraph({
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 160, line: 240 },
  children: [new TextRun({ text: label + " ", bold: true, font: FONT, size: SZ.small }),
             ...runs(lead, { size: SZ.small, bold: true }), ...runs(" " + rest, { size: SZ.small })],
});
const TCAP = (label, title) => [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 0 }, keepNext: true,
    children: [new TextRun({ text: label, font: FONT, size: SZ.tiny })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, keepNext: true,
    children: runs(title, { size: SZ.tiny }) }),
];
function table(header, rows, widths, opts = {}) {
  const line = { style: BorderStyle.SINGLE, size: 6, color: "000000" };
  const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  const total = widths.reduce((a, b) => a + b, 0);
  const mk = (cells, i, n) => new TableRow({
    cantSplit: true,
    children: cells.map((c, j) => new TableCell({
      width: { size: widths[j], type: WidthType.DXA },
      margins: { top: 30, bottom: 30, left: 50, right: 50 },
      borders: { left: none, right: none,
        top: i === 0 || i === 1 || (opts.ruleBefore || []).includes(i) ? line : none,
        bottom: i === n - 1 ? line : none },
      children: [new Paragraph({ alignment: j === 0 ? AlignmentType.LEFT : AlignmentType.CENTER, keepNext: i < n - 1,
        children: runs(c, { size: SZ.tiny, bold: i === 0 }) })],
    })),
  });
  const all = [header, ...rows];
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    alignment: AlignmentType.CENTER, rows: all.map((r, i) => mk(r, i, all.length)) });
}
const REF = (n, text) => new Paragraph({
  alignment: AlignmentType.LEFT, spacing: { after: 40, line: 240 },
  indent: { left: 360, hanging: 360 },
  children: [new TextRun({ text: `[${n}]\t`, font: FONT, size: SZ.small }), ...runs(text, { size: SZ.small })],
  tabStops: [{ type: TabStopType.LEFT, position: 360 }],
});

// ------------------------------------------------------------------ content
const title = [
  P("POWERSGD WITH ADAMW AT SMALL SCALE: RANK, WARM START, AND ERROR FEEDBACK IN COMMUNICATION-COMPRESSED LANGUAGE MODEL TRAINING",
    { align: AlignmentType.CENTER, size: SZ.title, bold: true, after: 200 }),
  P("ANDREW GYAKOBO", { align: AlignmentType.CENTER, size: SZ.small, bold: true, after: 120 }),
  P("Independent Researcher, Voorhees, NJ, USA", { align: AlignmentType.CENTER, size: SZ.small }),
  P("Email: andygyakobo@gmail.com", { align: AlignmentType.CENTER, size: SZ.small }),
  ...(process.env.CONTACT ? [P("Contact: " + process.env.CONTACT, { align: AlignmentType.CENTER, size: SZ.small })] : []),
  P("ORCID: 0009-0006-6820-0713", { align: AlignmentType.CENTER, size: SZ.small, after: 240 }),
  new Paragraph({
    alignment: AlignmentType.JUSTIFIED, spacing: { after: 0, line: 240 },
    border: { top: { style: BorderStyle.SINGLE, size: 4, color: "000000", space: 1 } },
    children: runs("**Abstract:** PowerSGD compresses the gradients exchanged in data-parallel training into low-rank factors, but it was designed and evaluated with SGD with momentum, whereas language models are trained with AdamW. We study PowerSGD with AdamW in a controlled small-scale setting: a 9.9M-parameter GPT-style model trained on TinyStories by four data-parallel workers for 98M tokens. All runs use a single-GPU simulator of the four workers that reproduces PyTorch's PowerSGD communication hook to within 10^{−5} in the final weights. Across ranks 1, 2, 4 and 8 (three seeds each), PowerSGD cut the data each worker sends per step by 141× to 19× (42× to 14× over the whole run, including uncompressed warm-up), at a cost in final validation loss of +0.53 to +0.05 nats relative to uncompressed training (1.888). Only rank 8 reached a loss target within 0.10 of the baseline, needing about 20% more steps. Error feedback was essential (removing it at rank 4 raised the final loss from 2.03 to 3.22) and warm start helped (2.13 without it). Lowering the learning rate did not close the gap. At equal data sent, every rank reached a far lower loss than uncompressed training. Code, logs and figures are public.", { size: SZ.body }),
  }),
  new Paragraph({
    alignment: AlignmentType.JUSTIFIED, spacing: { before: 120, after: 240, line: 240 },
    border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "000000", space: 1 } },
    children: [new TextRun({ text: "Index terms: ", bold: true, italics: true, font: FONT, size: SZ.body }),
      ...runs("Distributed training, gradient compression, PowerSGD, AdamW, communication efficiency, language models.", { size: SZ.body })],
  }),
];

const part1 = [
  HEAD("INTRODUCTION"),
  BODY("In data-parallel training, every worker computes a gradient on its own batch and the workers average their gradients before each optimizer step. When workers are connected by slow or shared networks, this exchange can dominate training time, which has motivated a large family of gradient-compression methods that send less data per step [1]–[3]."),
  BODY("PowerSGD [4] is among the most practical of these. It approximates each gradient matrix by a product of two thin factors computed with one step of power iteration, reuses the previous step's factor as a warm start, and carries the compression error forward to the next step (error feedback). It ships as a communication hook in PyTorch's DistributedDataParallel [5]. Its original evaluation, however, paired it with SGD with momentum on image classification and an LSTM language model [4], while Transformer language models are almost always trained with Adam or AdamW [6], [7]."),
  BODY("There are reasons to expect the pairing to matter. Adam's update depends non-linearly on the gradient through its second-moment estimate, and Tang et al. found that error-compensated compression applied directly to Adam's gradients slows convergence markedly, which led them to freeze the second moment after a warm-up phase [8]. On the other hand, PowerSGD has been used with Adam at large scale to train DALL-E, with ranks chosen so that no training-loss gap appeared early in training [9], and Xie et al. recently reported PowerSGD with Adam leaving a perplexity gap on 60M- and 130M-parameter LLaMA models [10]."),
  BODY("What is missing is a controlled account of how PowerSGD's three ingredients (rank, warm start and error feedback) behave with AdamW, measured over several seeds, together with what the compression actually buys in data sent. This paper provides one at small scale. Its contributions are:"),
  ENUM("A single-GPU simulator of *K* data-parallel workers that reproduces PyTorch's PowerSGD hook to within 10^{−5} in the final weights, including its random initialisation, so that multi-worker compression can be studied exactly on one consumer GPU."),
  ENUM("A rank sweep (1, 2, 4, 8; three seeds each) reporting final loss, steps to fixed loss targets, data sent and compression overhead."),
  ENUM("Ablations of warm start and error feedback with AdamW."),
  ENUM("A learning-rate sensitivity check and an equal-data comparison against uncompressed training."),
  BODY("The study measures convergence and communication volume, not wall-clock time over a network: no network is simulated, and Section VI discusses what follows from that."),

  HEAD("BACKGROUND AND RELATED WORK"),
  SUB("A. Gradient compression"),
  BODY("Quantization methods such as QSGD send fewer bits per gradient entry [1]; sparsification methods such as Deep Gradient Compression send only the largest entries [2]. Biased compressors converge reliably when the part of the gradient that is not sent is stored and added back at the next step, a technique called error feedback [3]. Whether compression shortens training in practice depends on the system: Agarwal et al. found that compression rarely speeds up training on fast data-centre networks once uncompressed communication is overlapped with computation [11]. Methods that synchronise less often, such as DiLoCo, reduce communication by a different route [12]."),
  SUB("B. PowerSGD"),
  BODY("For a gradient matrix *M* ∈ ℝ^{n×m} on worker *w* and rank *r*, PowerSGD [4] keeps a factor *Q* ∈ ℝ^{m×r} shared by all workers and computes"),
  EQ("*P* = Σ_{w} *M*_{w}*Q*,   *P̂* = orth(*P*),", 1),
  EQ("*Q′* = (1/*K*) Σ_{w} *M*_{w}^{⊤}*P̂*,   *M̃* = *P̂Q′*^{⊤},", 2),
  P("where the two sums are all-reduce operations and *M̃* replaces the averaged gradient. Each worker sends (*n* + *m*)*r* numbers instead of *nm*. With warm start, *Q′* becomes the next step's *Q*; without it, *Q* is drawn at random every step. With error feedback, each worker adds *M*_{w} − *M̃* to its next gradient. Vectors, and matrices for which compression would save less than a factor of two, are averaged uncompressed. In PyTorch's implementation, compression starts after a set number of uncompressed steps."),
  SUB("C. Compression with Adam"),
  BODY("Tang et al. attribute the failure of naive error-compensated compression with Adam to the non-linear second-moment term and propose 1-bit Adam, which compresses only after Adam's variance has been frozen [8]. DALL-E's training used PowerSGD with an Adam variant and kept *Q* fixed at its random initial value, reporting that resampling *Q* at every step hurt performance [9]. Xie et al. argue that the warm-started power iteration can lock onto the wrong subspace, propose PowerSGD+, which periodically recomputes the subspace with an SVD, and report validation perplexities of 36.11 (rank 4) and 32.57 (rank 8) for PowerSGD against 29.88 uncompressed on a 60M-parameter LLaMA model trained with Adam [10]. Our study is complementary: smaller, but with seed replication, a wider rank range, ablations of warm start and error feedback, and a learning-rate check."),

  HEAD("METHOD"),
  SUB("A. Simulating K workers on one GPU"),
  BODY("The simulator holds one copy of the model. At each step it draws a separate batch for each of *K* = 4 virtual workers, computes and stores each worker's gradient, combines the *K* gradients exactly as the distributed method would, and applies one optimizer step. Because all workers in synchronous data-parallel training hold identical weights, this is arithmetically the same computation as *K* real workers, up to floating-point summation order. Its PowerSGD reproduces PyTorch's powerSGD_hook: the same compress-or-not rule, the same orthogonalisation routine, warm start, error feedback computed against the aggregated approximation, uncompressed steps before compression starts, and the same seeding of the random initial *Q*, including the grouping of tensors by gradient bucket."),
  BODY("*Validation.* We trained the same model from the same initial weights and batches with four real CPU processes (PyTorch DistributedDataParallel with the PowerSGD hook, gloo backend) and with the simulator, for 30 steps on synthetic data, in five configurations: uncompressed, PowerSGD at ranks 1 and 4, and rank 4 without warm start or without error feedback. In every configuration the largest absolute difference between the two sets of final weights was below 10^{−5} (largest weight magnitude 1.02). The test is part of the released code."),
  SUB("B. Model and data"),
  BODY("The model is a decoder-only Transformer in the style of GPT-2 [13] with 6 layers, 5 attention heads, width 160, context length 256 and the GPT-2 vocabulary (50,304 entries after padding), with tied input and output embeddings: 9,936,960 parameters, of which the token embedding holds 8,048,640 (81.0%). It is trained on TinyStories [14] (474M training tokens, 4.77M validation tokens after GPT-2 tokenisation)."),
  SUB("C. Training"),
  BODY("Each of the four workers processes 16 sequences of 256 tokens per step (16,384 tokens per step in total) for 6,000 steps (98.3M tokens). The optimizer is AdamW (β_{1} = 0.9, β_{2} = 0.95, weight decay 0.1 on matrices only), applied to the combined gradient after clipping its norm to 1.0. The learning rate warms up linearly over 100 steps to its peak and then follows a cosine decay to 10% of the peak. PowerSGD starts after the same 100 steps, which are averaged uncompressed. Each setup is run with seeds 0, 1 and 2, which set the initial weights and the workers' batch order; PowerSGD's own random seed is fixed at PyTorch's default. All runs used one NVIDIA RTX 3070 Ti (8 GB) and PyTorch 2.16.0 (CUDA 13.2 build)."),
  BODY("*Learning rate.* We tuned the peak learning rate on the uncompressed baseline (seed 0) over {5×10^{−4}, 10^{−3}, 2×10^{−3}, 4×10^{−3}, 8×10^{−3}} and used the best, 4×10^{−3}, for every setup. Section IV-D checks PowerSGD's own sensitivity."),
  SUB("D. Setups and measurements"),
  BODY("We compare uncompressed averaging (DDP) with PowerSGD at ranks 1, 2, 4 and 8, and with two ablations at rank 4: no warm start (a fresh random *Q* every step) and no error feedback. We report:"),
  BULLET("**Validation loss**, every 100 steps, on 50 held-out batches (204,800 tokens; the same batches for every run)."),
  BULLET("**Steps to target**: the first evaluation at or below a target. The targets were fixed from the DDP runs before the other runs were examined: 1.908 (DDP's mean final loss + 0.02) and 1.988 (+ 0.10)."),
  BULLET("**Data sent per worker**: the number of values each worker contributes to the all-reduce, times 4 bytes. A ring all-reduce moves 2(*K* − 1)/*K* = 1.5 times this over each worker's link; the factor is the same for every method and is left out."),
  BULLET("**Compression overhead**: the GPU time spent compressing and decompressing, per worker, as a share of the time spent on forward and backward passes and the optimizer step."),
];

const wide = [
  image("fig_rank_sweep.png", 6.2),
  CAPTION("Figure 1:", "Higher PowerSGD ranks end closer to uncompressed training, but every rank reaches a lower loss than uncompressed training for the same data sent.",
    "Validation loss of DDP and PowerSGD at ranks 1–8 (a) against training step and (b) against cumulative data sent per worker (log scale). Lines are means over 3 seeds; shaded bands span the lowest and highest seed. The y-axis is cut at 3.0, which hides the first few hundred steps. PowerSGD's first 100 steps are uncompressed, so its curves in (b) start near 4 GB."),
  ...TCAP("Table 1", "Final validation loss after 6,000 steps (mean ± SD over 3 seeds), data each worker sent over the whole run, compression factor per compressed step (Per step) and over the whole run including 100 uncompressed steps (Whole run), steps to the loose target (1.988; one value per seed; – = not reached), and compression overhead as a share of compute time."),
  table(["Setup", "Final loss", "Δ vs DDP", "Sent (GB)", "Per step", "Whole run", "Steps to 1.988", "Overhead"], [
    ["DDP (uncompressed)", "1.888 ± 0.009", "–", "238.5", "1×", "1×", "3900 / 4100 / 4200", "1.8%"],
    ["PowerSGD *r* = 1", "2.416 ± 0.014", "+0.528", "5.64", "141×", "42×", "–", "22.9%"],
    ["PowerSGD *r* = 2", "2.190 ± 0.011", "+0.302", "7.20", "73×", "33×", "–", "26.9%"],
    ["PowerSGD *r* = 4", "2.032 ± 0.012", "+0.144", "10.33", "37×", "23×", "–", "30.0%"],
    ["PowerSGD *r* = 8", "1.942 ± 0.010", "+0.054", "16.58", "19×", "14×", "4600 / 5000 / 5000", "30.8%"],
    ["*r* = 4, no warm start", "2.133 ± 0.017", "+0.245", "10.33", "37×", "23×", "–", "32.2%"],
    ["*r* = 4, no error feedback", "3.225 ± 0.004", "+1.337", "10.33", "37×", "23×", "–", "25.4%"],
  ], [1900, 1250, 900, 900, 800, 900, 1500, 850], { ruleBefore: [6] }),
  P("", { after: 160 }),
];

const part2 = [
  HEAD("RESULTS"),
  SUB("A. Rank sweep"),
  BODY("Table 1 and Fig. 1a summarise the runs. PowerSGD's final validation loss was higher than DDP's at every rank, and the gap shrank steadily as the rank grew: +0.528 at rank 1, +0.302 at rank 2, +0.144 at rank 4 and +0.054 at rank 8. The gap was far larger than seed-to-seed variation: paired by seed, the rank-8 gap ranged from 0.054 to 0.055 and the rank-4 gap from 0.135 to 0.154, while the standard deviation of the final loss within any setup was at most 0.017. In perplexity, DDP reached 6.60 and rank 8 reached 6.97 (5.6% higher); rank 4 reached 7.63 (15.5% higher)."),
  BODY("No PowerSGD setup reached the tight target (1.908) within 6,000 steps. Rank 8 was the only one to reach the loose target (1.988), at steps 4,600, 5,000 and 5,000 for the three seeds, against 3,900, 4,100 and 4,200 for DDP: about 20% more steps on average."),
  SUB("B. Loss for the same data sent"),
  BODY("Measured against the data sent (Fig. 1b), the picture reverses. Each worker sent 238.5 GB under DDP and between 5.6 and 16.6 GB under PowerSGD. At 10.3 GB per worker, rank 4 had reached a validation loss of 2.035 and DDP 3.302; at 16.5 GB, rank 8 had reached 1.946 and DDP 2.904. For a fixed small budget of data, lower ranks did best: at 5.6 GB the losses were 2.431, 2.599, 2.713 and 2.780 for ranks 1, 2, 4 and 8. This comparison favours PowerSGD somewhat, because DDP's curve at these budgets comes from early in its learning-rate schedule, whereas a DDP run planned for so few steps would decay its learning rate sooner."),
  BODY("The per-step compression factor overstates the saving over a whole run. The 100 uncompressed warm-up steps alone sent 3.97 GB per worker, more than half of what rank 1 and rank 2 sent in total. The token embedding dominates what is sent: at rank 4 its two factors account for 201,856 of the 269,120 values each worker sends per step (75%)."),
  SUB("C. Warm start and error feedback"),
  BODY("Fig. 2 shows the two ablations at rank 4. Without error feedback, training progressed slowly throughout and ended at a loss of 3.225, against 2.032 with it. Without warm start, the final loss was 2.133, 0.10 higher than with it, a difference present for every seed (paired gaps to DDP of 0.226 to 0.262 without warm start, against 0.135 to 0.154 with it). Both mechanisms of the original design therefore carry over to AdamW in this setting, and error feedback is indispensable."),
  image("fig_ablation.png", 2.85),
  CAPTION("Figure 2:", "Error feedback is essential and warm start helps when PowerSGD is paired with AdamW.",
    "Validation loss against step for DDP, PowerSGD at rank 4, and rank 4 without warm start or without error feedback. Lines are means over 3 seeds; shaded bands span the lowest and highest seed. The y-axis is cut at 4.0."),
  SUB("D. Learning-rate sensitivity"),
  BODY("Because the learning rate was tuned on DDP, PowerSGD might simply prefer another one. Table 2 shows that it does not: at rank 4, lowering the peak learning rate raised the final loss (2.137 at 10^{−3}, 2.055 at 2×10^{−3}), and so did raising it (2.050 at 8×10^{−3}). Both methods did best at 4×10^{−3}, where the gap was smallest. These are single-seed runs over four values, so they bound the effect of the learning rate rather than map it."),
  ...TCAP("Table 2", "Final validation loss against peak learning rate (seed 0). DDP's 8e-3 run is part of the baseline tuning sweep."),
  table(["Peak LR", "5e-4", "1e-3", "2e-3", "4e-3", "8e-3"], [
    ["DDP", "2.052", "1.941", "1.903", "1.879", "1.879"],
    ["PowerSGD *r* = 4", "–", "2.137", "2.055", "2.020", "2.050"],
  ], [1310, 570, 570, 570, 570, 570]),
  P("", { after: 120 }),
  SUB("E. Compression overhead"),
  BODY("Compressing and decompressing took 23% to 31% as much GPU time as the rest of each step for ranks 1 to 8 (Table 1). At this model size the forward and backward passes are short, so the orthogonalisation and the extra matrix products are a noticeable cost; PowerSGD pays off only where the time it saves on the network exceeds this."),

  HEAD("DISCUSSION"),
  BODY("*Consistency with prior work.* The direction and rough size of the gap agree with Xie et al.'s Adam-based results [10]: their PowerSGD perplexity was about 21% above uncompressed training at rank 4 and 9% at rank 8 on a 60M-parameter model; ours was 15.5% and 5.6% on a 9.9M-parameter model. The settings differ in model, data and training length, so we do not compare the figures further."),
  BODY("*Warm start.* Xie et al. argue that warm start can trap PowerSGD in a stale subspace [10]. In our runs, removing warm start made results worse for every seed. This is consistent with DALL-E's report that resampling *Q* every step hurt [9]; it does not rule out the failure they construct, which may need longer training or noisier gradients to appear."),
  BODY("*When it is worth it.* PowerSGD with AdamW traded accuracy per step for a 14–42× reduction in data sent. Whether that trade shortens training depends on how much of each step is spent communicating, which our single-GPU study does not measure: on fast networks with overlapped communication, compression rarely helps [11], while on slow links the equal-data comparison suggests large gains. Rank 8 came within 0.054 of the baseline with 14× less data, which makes higher ranks the practical choice when final quality matters."),

  HEAD("LIMITATIONS"),
  BODY("The study uses one small model, one dataset, independent and identically distributed data across workers, four workers and one training length. Wall-clock times are not reported: no network is simulated, and the overhead figures are single-GPU compute times. The simulator reproduces PyTorch's hook with one gradient bucket; real multi-bucket training seeds *Q* differently but computes the same quantities. The learning rate was tuned on the baseline, and the PowerSGD learning-rate check used one seed. The model's parameters are dominated by its embedding table, which may make low-rank compression behave differently than in larger models, where Transformer blocks dominate."),

  HEAD("CONCLUSION"),
  BODY("Paired with AdamW on a small language model, PowerSGD reduced the data each worker sends by 14–42× over a run, at a cost of 0.05 to 0.53 nats of final validation loss depending on rank. Error feedback was essential, warm start helped, and retuning the learning rate did not remove the gap. For the same data sent, every rank reached a far lower loss than uncompressed training. The exact single-GPU simulator used here makes such studies possible on consumer hardware, and is released with all logs."),

  HEAD_UN("DATA AND CODE AVAILABILITY"),
  P("Code, run logs, figures and the simulator's equivalence test are available at https://github.com/Gyakobo/comm-aware-training; the exact version used here (release v1.0-icaibdaqs) is archived on Zenodo at https://doi.org/10.5281/zenodo.25639433.", { align: AlignmentType.LEFT, indent: { firstLine: 284 } }),

  HEAD_UN("REFERENCES"),
  REF(1, "D. Alistarh, D. Grubic, J. Li, R. Tomioka, and M. Vojnovic, “QSGD: Communication-Efficient SGD via Gradient Quantization and Encoding,” arXiv preprint arXiv:1610.02132, 2016."),
  REF(2, "Y. Lin, S. Han, H. Mao, Y. Wang, and W. J. Dally, “Deep Gradient Compression: Reducing the Communication Bandwidth for Distributed Training,” in *Int. Conf. Learning Representations (ICLR)*, 2018, arXiv:1712.01887."),
  REF(3, "S. P. Karimireddy, Q. Rebjock, S. U. Stich, and M. Jaggi, “Error Feedback Fixes SignSGD and other Gradient Compression Schemes,” in *Proc. 36th Int. Conf. Machine Learning (ICML)*, 2019, arXiv:1901.09847."),
  REF(4, "T. Vogels, S. P. Karimireddy, and M. Jaggi, “PowerSGD: Practical Low-Rank Gradient Compression for Distributed Optimization,” in *Advances in Neural Information Processing Systems (NeurIPS)*, 2019, arXiv:1905.13727."),
  REF(5, "S. Li, Y. Zhao, R. Varma, O. Salpekar, P. Noordhuis, T. Li, A. Paszke, J. Smith, B. Vaughan, P. Damania, and S. Chintala, “PyTorch Distributed: Experiences on Accelerating Data Parallel Training,” *Proc. VLDB Endowment*, 2020, arXiv:2006.15704."),
  REF(6, "D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization,” in *Int. Conf. Learning Representations (ICLR)*, 2015, arXiv:1412.6980."),
  REF(7, "I. Loshchilov and F. Hutter, “Decoupled Weight Decay Regularization,” in *Int. Conf. Learning Representations (ICLR)*, 2019, arXiv:1711.05101."),
  REF(8, "H. Tang, S. Gan, A. A. Awan, S. Rajbhandari, C. Li, X. Lian, J. Liu, C. Zhang, and Y. He, “1-bit Adam: Communication Efficient Large-Scale Training with Adam's Convergence Speed,” in *Proc. 38th Int. Conf. Machine Learning (ICML)*, 2021, arXiv:2102.02888."),
  REF(9, "A. Ramesh, M. Pavlov, G. Goh, S. Gray, C. Voss, A. Radford, M. Chen, and I. Sutskever, “Zero-Shot Text-to-Image Generation,” in *Proc. 38th Int. Conf. Machine Learning (ICML)*, 2021, arXiv:2102.12092."),
  REF(10, "S. Xie, C. Chen, and K. Yuan, “From PowerSGD to PowerSGD+: Low-Rank Gradient Compression for Distributed Optimization with Convergence Guarantees,” arXiv preprint arXiv:2509.11254, 2025."),
  REF(11, "S. Agarwal, H. Wang, S. Venkataraman, and D. Papailiopoulos, “On the Utility of Gradient Compression in Distributed Training Systems,” in *Proc. Machine Learning and Systems (MLSys)*, 2022, arXiv:2103.00543."),
  REF(12, "A. Douillard, Q. Feng, A. A. Rusu, R. Chhaparia, Y. Donchev, A. Kuncoro, M. Ranzato, A. Szlam, and J. Shen, “DiLoCo: Distributed Low-Communication Training of Language Models,” arXiv preprint arXiv:2311.08105, 2023."),
  REF(13, "A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, and I. Sutskever, “Language Models are Unsupervised Multitask Learners,” OpenAI technical report, 2019."),
  REF(14, "R. Eldan and Y. Li, “TinyStories: How Small Can Language Models Be and Still Speak Coherent English?” arXiv preprint arXiv:2305.07759, 2023."),
];

// ------------------------------------------------------------------ document
const page = { size: { width: 11909, height: 16834 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440, header: 540, footer: 720 } };
const footer = () => ({ default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
  children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: SZ.small })] })] }) });
const doc = new Document({
  creator: "Andrew Gyakobo",
  title: "PowerSGD with AdamW at Small Scale",
  styles: { default: { document: { run: { font: FONT, size: SZ.body } } } },
  numbering: { config: [
    { reference: "heads", levels: [{ level: 0, format: LevelFormat.UPPER_ROMAN, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 520, hanging: 520 } }, run: { bold: true, font: FONT, size: SZ.body } } }] },
    { reference: "contrib", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1)", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 360, hanging: 260 } }, run: { font: FONT, size: SZ.body } } }] },
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 360, hanging: 200 } }, run: { font: FONT, size: SZ.body } } }] },
  ] },
  sections: [
    { properties: { page, column: { count: 1 } }, footers: footer(), children: title },
    { properties: { page, type: SectionType.CONTINUOUS, column: { count: 2, space: 360 } }, footers: footer(), children: part1 },
    { properties: { page, type: SectionType.CONTINUOUS, column: { count: 1 } }, footers: footer(), children: wide },
    { properties: { page, type: SectionType.CONTINUOUS, column: { count: 2, space: 360 } }, footers: footer(), children: part2 },
  ],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(OUT, b); console.log("wrote", OUT); });
