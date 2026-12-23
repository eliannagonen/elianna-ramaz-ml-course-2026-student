# HW04 Writeup — Neural Networks

Worth **10 points** (2 points per question), graded by the teacher.

## How to answer

1. Run `uv run python analysis.py`. It saves `ablation_curves.png` and
   `ablation_table.txt`.
2. Each lettered part (a, b) lists numbered items. Answer **every** item, in one
   or two sentences each, and label your answers (i), (ii), (iii) so the grader
   can find them.
3. Where an item says **give numbers**, copy them from your own table (three
   decimal places). Where it says **concept**, no numbers are needed.
4. Replace every answer placeholder (the line reading "your answer here" in square
   brackets) and fill in the empty cells of the Question 1 table. A part left as
   the placeholder scores 0.

## Reading your table

Both configurations were trained three times (three seeds). The table has two
sections:

- **Per-run table:** one row per run.
- **Summary table:** one row per metric per configuration, with columns `mean`,
  `spread` (`max - min`), `min`, and `max` across the three seeds. A metric's
  **range** is its `min` to `max`.

What the metric names mean:

| Name | Meaning |
|---|---|
| `final_*` | the value at the last epoch (epoch 40) |
| `best_*`, `test_acc` | the value at the epoch with the lowest validation loss (the checkpoint `train` restores) |
| `gen_gap` | `final_val` loss minus `final_train` loss |

The training loss starts high (about 2 in epoch 1, close to guessing among 10
classes) and falls quickly. That is expected, not a sign of a bug.

---

## Question 1: Reading the Table (2 pts: 1 for the table, 1 for parts a and b)

Fill in this table from the **summary** section of `ablation_table.txt` (read the
`mean` or `spread` column of the named row):

| Config | test_acc mean | test_acc spread | final_val_acc mean | gen_gap mean |
|---:|---:|---:|---:|---:|
| baseline | 0.815| 0.0113| 0.8264| 0.7597|
| dropout_schedule | 0.8227| 0.0042| 0.8308| 0.3099|

**a)** Look at `gen_gap` and at the loss curves in `ablation_curves.png`.

1. **Give numbers:** which configuration has the smaller `gen_gap`, and what are
   both means?
2. **Concept:** in one sentence, what does the gap between training loss and
   validation loss tell you about how a model will do on new data?
3. **Concept:** the `dropout_schedule` training loss is measured with dropout
   switched **on**, while validation loss is measured with it off. Does that make
   its gap look larger or smaller than its true generalization gap? Say why.

  (i) The dropout_schedule configuration has a smaller gen_gap (mean = 0.3099) than the baseline configuration (mean = 0.7597).
  
  (ii) A large gap means the model performs really well on the training data, but not as well on new data, which is evidence of overfitting.

  (iii) Training is much more difficult because dropout disables certain neurons in the network, so the training loss increases. Since gen_gap is the (validation loss) - (training loss), a bigger training loss creates a smaller gap than its true generalization gap (if both training and validation were under the same conditions). 

**b)** Look at `best_val_acc` (the validation accuracy of the restored
checkpoint).

1. **Give numbers:** which configuration has the higher mean `best_val_acc`, and
   what are both means? Is it the same configuration as in (a)?
2. **Concept:** explain why "smallest gap" and "highest accuracy" can pick
   different configurations, and describe a made-up configuration that would win
   on one and lose on the other.

  (i) The dropout_schedule configuration has a higher mean best_val_acc (mean = 0.8304) than the baseline configuration (mean = 0.8234). The same config with the higher mean best_val_acc (the dropout config) is the same one with the smaller gen_gap. 
  
  (ii) A model can have a small gap because it performs similarly on training and validation data, even if both losses are relatively high. Another model could have a larger gap but still achieve higher accuracy. For example, Model A could have training loss = 0.40 and validation loss = 0.45. Its gap is only 0.05, but its accuracy is 75%. On the other hand, Model B could have training loss = 0.10 and validation loss = 0.60. Its gap is 0.50, but its accuracy is 85%. Model A has the smallest gap, but Model B has the highest accuracy. 

---

## Question 2: The Effect of Dropout (2 pts: 1 per part)

**a)** Use the **epochs 1-5 table** (training loss per epoch).

1. **Give numbers:** which configuration has the lower training loss in epochs
   1-5? Give both configurations' epoch-5 values.
2. **Concept:** why does dropout have that effect? Explain it in terms of what
   dropout does to the network on each training step.

  (i) The baseline config has the lower training loss in all 5 epochs. The epoch 5 values are: baseline=0.519, dropout_schedule=0.607.

  (ii) Dropout randomly sets outputs to zero, so the network has fewer neurons to work with and has to learn to make predictions with missing data. The network has fewer active outputs available on each training step, making the prediction task harder and generally increasing training loss. 

**b)** Use the summary rows `best_val_loss`, `final_val_loss`, `best_val_acc`,
and `final_val_acc`. Every run trained all 40 epochs, but `train` hands back the
checkpoint from the epoch with the lowest validation loss.

1. **Give numbers:** the mean of each of those four rows, for both configurations
   (eight numbers).
2. Which measure, loss or accuracy, shows more damage from training too long, and
   which configuration suffers more?
3. **Concept:** how can a model get worse in one of these measures while barely
   moving in the other?

  (i) 
Baseline configuration: best_val_loss = 0.5197, final_val_loss = 0.7875, best_val_acc = 0.8234, final_val_acc = 0.8264. 
Dropout configuration: best_val_loss = 0.4909, final_val_loss = 0.5064, best_val_acc = 0.8304, final_val_acc = 0.8308.

  (ii) Loss shows more damage from training too long because validation loss increases much more between the best checkpoint and the final epoch than accuracy changes. The baseline configuration suffers more: its validation loss increases by 0.268, compared with only 0.016 for dropout_schedule. 

  (iii) Accuracy depends on the model predicting the correct class, but the loss depends on how confident the model is in its prediction. For example, a model might still predict the correct class but become much less confident in that prediction. Its accuracy stays the same, but its loss increases.

---

## Question 3: Surviving Seed Noise (2 pts: 1 per part)

The three runs of one configuration differ only in their random seed, so any
difference among them is pure chance. A configuration's **range** across its
three seeds (`min` to `max` in the summary table) shows how far luck alone can
move a number.

**The rule:** a difference between the two configurations counts only if their
ranges **do not overlap**. (With only three seeds this is a rough guide, not a
proof.)

**a)** Apply the rule to the `gen_gap` rows.

1. **Give numbers:** each configuration's range (`min` to `max`).
2. Do the two ranges overlap?
3. Is the difference between the configurations real, or inside the noise?

  (i) Baseline config: min=0.7481, max=0.7807. Dropout config: min=0.2975, max=0.3191.

  (ii) No, they don't overlap.

  (iii) The difference between the configurations is larger than the seed-to-seed variation, which suggests that the smaller gen_gap with dropout_schedule is a real effect rather than just random chance.

**b)** Apply the rule to the `test_acc` rows.

1. **Give numbers:** each configuration's range.
2. Do the two ranges overlap?
3. If they overlap: what would you have concluded from a single run (one seed,
   the way most people run it), and why would that conclusion have been
   unjustified? If they do **not** overlap in your run: say so, then answer
   items 1-3 again for the metric whose two ranges overlap the most.

  (i) Baseline config: min=0.8110, max=0.8223. Dropout config: min=0.8203, max=0.8245.

  (ii) Yes, they overlap from 0.8203-0.8223. 

  (iii) If I had only run seed 0, I would compare baseline test accuracy (0.8110) with dropout test accuracy (0.8245). I would conclude that dropout_schedule has higher test accuracy. However, this would be unjustified because the ranges overlap, meaning the observed difference could be due to random seed variation instead of a consistent improvement.

---

## Question 4: Train Mode vs Eval Mode (2 pts: 1 per part)

This question is about a kind of bug that is a common source of silent failures
in PyTorch. It is about concepts: no table numbers are needed.

**a)** Suppose your `Dropout.forward` ignored `self.training` and always applied
the mask, including during validation.

1. What would happen to the predictions if you validated the same data twice?
2. What effect on accuracy would you usually expect?
3. Could one particular evaluation still give the same or higher accuracy? Why?

  (i) The dropout might not zero the same neuron output each time, so the same input can produce different predictions on two validation runs, making evaluation inconsistent. 

  (ii) The model would be evaluated with randomly disabled neurons, even though it was trained to use the full network during evaluation. This would usually reduce accuracy and make predictions less reliable. 

  (iii) Yes, it could occasionally result in a better prediction for a particular example, so one evaluation could coincidentally have the same or higher accuracy.

**b)** Consider an `MLP` built with `use_batchnorm=True` (not one of the
ablation configs, but your `MLP` supports it). Your `validate` calls
`model.eval()` itself, because the spec requires it. Suppose it did not, so the
model were still in training mode while validating.

1. What does batch norm compute its statistics from in training mode, and what
   does it use in eval mode?
2. Why does that change the numbers you would see?

  (i) In training mode, batch norm calculates the mean and variance using the current mini-batch. In evaluation mode, it uses running averages of the mean and variance accumulated during training. 

  (ii) If validation happens in training mode, each example is normalized using statistics from its current batch. Therefore, the same example could be normalized differently depending on which other examples are in its batch, changing the model's predictions and the validation results.

---

## Question 5: Design Reflection (2 pts: 1 per priority)

Even with dropout and the schedule, the `dropout_schedule` train/val gap does not
close completely (see its `gen_gap` in the table and its panel in
`ablation_curves.png`).

Name **two things you would try next** to shrink that gap, ranked in priority
order. For each priority:

1. **What you would change.** At least one of your two priorities must name a
   **concrete value** (for example a specific dropout rate, not "more dropout").
2. **Why,** in one sentence, tied to what your curves or table show.
3. For the priority with the concrete value: what in your own results (for
   example, how large the remaining gap is) makes that value a reasonable
   starting point?

**Priority 1:**

  (i) I would increase the dropout rate from 0.3 to 0.4.

  (ii) The dropout_schedule configuration had a much smaller generalization gap (0.310) than the baseline (0.760), suggesting that dropout helps reduce overfitting.
  
  (iii)  Since there is still a generalization gap of 0.310, increasing dropout slightly to 0.4 seems like a reasonable next step to see if it can reduce the gap further without making it too difficult for the model to learn.

**Priority 2:**

  (i) I would reduce the number of neurons in the hidden layers.
  
  (ii) Even with dropout, the model still has a generalization gap of 0.310, suggesting that reducing the model's complexity might help it generalize better.
  
  (iii) A smaller network would have fewer parameters and less capacity to memorize the training data, which could help reduce overfitting.