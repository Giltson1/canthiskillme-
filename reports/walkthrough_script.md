# Walkthrough script: checkpoint conversation (Thu 12/3, ~5 min)

## 1. The question (30 s)
> "Calling a poisonous mushroom edible is much worse than the reverse. So we asked: if you train a CNN to recognise the *species* and then look up whether that species is poisonous, does it catch more poisonous mushrooms than the same CNN trained to answer poisonous-or-not directly? Our main number is recall: the share of poisonous mushrooms we catch."

## 2. Data (1 min)
- DF20-Mini: about 36,000 expert-labeled photos, 182 species, 6 genera.
- Poisonous labels come from the FungiCLEF 2023 species list. 14 species are poisonous, about 13% of the images.
- Mostly Amanita: about half of Amanita images are poisonous, but almost no Russula and no Boletus.
- **Split by observation, not by photo.** One sighting often has several photos, so every photo of the same mushroom stays on one side. That's 70/15/15 within each species, so every species shows up in every split.

## 3. What we tried (1 min)
- Same ImageNet-pretrained ResNet-18 and the same settings for both models; only the output changes.
  - **Model A** predicts the 182 species, then we look up whether the predicted species is poisonous.
  - **Model B** predicts poisonous or not directly.
- **Baseline:** always say "not poisonous". That's already 87% accurate and catches zero, which is why accuracy alone misleads here.
- 12 epochs each on a free Colab GPU, about half an hour per model. For each model we keep the epoch with the lowest validation loss, then score it once on the test set.

## 4. The figure (1.5 min) *(point at Figure 1)*
- "Left group, recall: A caught **77%** of the 680 poisonous test images, B caught **69%**. That's 159 missed versus 212."
- "We expected a trade-off, where the model that catches more also raises more false alarms. It didn't happen: **A is also more precise, 82% vs. 71%**, with fewer false alarms (115 vs. 191)."
- If you have the per-genus chart: the gap is biggest where poisonous examples are rare. In Clitocybe A caught 57% and B 17%; in Agaricus, 70% vs. 48%. On Amanita, which has most of the poisonous images, they're close. Both models catch only a third of poisonous Russula.
- **Our guess at why (say it's a hypothesis):** "poisonous" isn't one look. It's 14 unrelated species from 5 genera. B has to learn all of those looks as one class from few examples. A learns each species as its own class, so a rare poisonous species is still a distinct target.

## 5. Caveats and next steps (45 s)
- "This is one run per model. Next we do two more seeds per model to see if the 8-point gap holds."
- "Then we compare at equal precision with precision–recall curves, and try lowering B's threshold to see if it can catch up."
- "On the poster today: the question, the split, Figure 1 and the per-genus chart."

## Likely questions

| They ask | Answer |
|---|---|
| What's the baseline? | Always "not poisonous": 87.4% accuracy, 0% recall. |
| How did you split the data? | By observation (one sighting = all its photos), 70/15/15 within each species. No mushroom is in both train and test. |
| Is the difference real? | It's a single seed, so we can't say yet. Seeds 1 and 2 are next. 53 more poisonous images caught out of 680 is a sizable gap, though. |
| Why not weight the poisonous class or tune B's threshold? | Both models use plain settings so the comparison is fair. Lowering B's threshold is our planned follow-up. |
| Why did B keep epoch 5 of 12? | Its validation loss was lowest there and then rose, so it started to overfit early. A kept epoch 10. |
| Species accuracy is only 54%, isn't that low? | It's 182 look-alike species in 12 epochs. A doesn't need the exact species, just one with the right label. Most of its species mistakes still land on the correct poisonous/edible side.\* |
| Can you trust the poisonous labels? | They're the FungiCLEF 2023 competition's list. All 182 species are covered, none conflicting. |
| Is this safe to use? | No. It's a class project, not a guide to what's safe to eat. |

\* Inferred, not measured: A had 54% species accuracy but 95% poisonous/edible accuracy, so most of its species mistakes can't have changed the poisonous call. The exact share can be computed from `test_preds.csv`.

## Feedback to ask for
- Is the per-genus chart clear without explanation?
- Would comparing the models at equal precision convince you, or is the current comparison enough?

## Partner's feedback (fill in during class)
- **Clear:**
- **Confusing:**
- **Suggestion:**
