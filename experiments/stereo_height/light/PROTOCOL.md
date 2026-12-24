# Counterfactual lighting for the same geometry

In [the first comparison](../PROTOCOL.md) adding appearance agreement helped ordinary scenes, but lost to the depth control when the same terrain had uniform reflectance and no face shading. Treat all those outcomes as development evidence for this follow-up. No fit or selection uses a previous test scene.

## Draws

Use the original 6,144 training and 768 development layouts and images. Generate their matched unshaded exposures. Retain each optical draw, including sensor errors and the same exact geometric target, under both appearances. Use a new seed, **826891**, for 1,536 regular and 768 oblique test layouts, each with both appearances. On the first 768 regular layouts also use a weak-contrast blend of 25% ordinary and 75% unshaded pixel values, rounded to the nearest integer. This tests an intermediate cue strength. It is not an independent scene or a physical relighting model. Also retain 768 separate degraded views. Use 826909 only for a small pipeline test, with the prior pilot's fit and development data. No adaptation on any of these evaluation images.

## Comparisons

Keep the fixed projection, coverage mask, model dimensions, precision and supervised objective of [the raw-pair study](../PROTOCOL.md). Never add a point or use the training targets to supply coverage. Preserve the original frozen depth and agreement networks at their original cutoffs. Compare four newly trained alternatives. Each sees 122,880 examples, 3,840 gradient updates of batch size 32, the same optimizer, 20 learning-rate intervals and seed 394351.

1. **Mixed depth.** At each paired set of epochs, randomly assign one appearance per scene and use its complement the next epoch. Shuffle whole scenes within each epoch. Use depth only.
2. **Mixed agreement.** Same draws and order as mixed depth with the same six photometric channels as the previous agreement network.
3. **Paired agreement.** Use 16 scenes per minibatch with both observations. Visit every scene once across two epochs. Keep the supervised mean over the 32 examples. This controls for correlated batch members.
4. **Consistent agreement.** The same paired batches plus a consistency penalty between predicted score maps of the same terrain. Average the squared difference in sigmoid scores, weighting positive cells five times as much, and add it with weight 0.5. Require a measured plane in both views for this penalty. Apply no consistency term at evaluation.

Use the same sequence of paired shuffles for the two paired methods. Select each checkpoint and cutoff by maximizing the smaller of the two development intersection-over-union values, followed by the larger cutoff within an epoch and the earlier epoch across epochs. Take the strongest development score, preferring mixed depth, mixed agreement, paired agreement and consistent agreement in that order at an exact tie. This selects a model for further comparison only.

## Outcomes

The primary contrast is **mixed agreement minus frozen agreement on the fresh unshaded layouts**. Also test whether ordinary overlap decreases by more than 1.5 percentage points using the lower endpoint of the paired 95% interval. Compare the consistency term against its matched control and both against mixed agreement. Repeat on oblique, weak-contrast and degraded views. Report scene-paired intervals (4,000 resamples), positive recall, completely missed regions, false alarm counts and accuracy conditional on appearance. Keep every unavailable observation in the scores. Report change on the same layouts with geometry held fixed. Rebuild the measurements and refit each network independently. No new mechanical comparison is implied by this image score.
