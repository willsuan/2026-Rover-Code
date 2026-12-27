# Does a reader help on the same measurements?

This is a small offline exercise on previously published stream spectra. No team member has been scored. Prior software results were known when we designed the exercise. It cannot establish rover accuracy. A team member who has already seen the lab values, the UV demo, its charts or the results briefing should choose **Practice**. A facilitator can keep the scored groups separate.

## Question one · a first reading

1. Give each reader **one** standalone HTML form, alternating A and B across readers. Run offline. Keep the answer key, suggestions and the main app away from the first reading. The two forms reserve different brooks. One has 16 tests and 24 earlier examples, the other eight tests and 48 earlier examples. A reader who opens both forms sees material from both brooks. Treat that as practice. Ask readers to work independently without external tools.
2. Each question asks for dissolved organic carbon in mg/L, using measured optical absorption coefficients from 250 through 700 nm. A reader may examine the same labeled training examples as the model. All training observations come from the other brook before 2025. Every test observation is from 2025. No future lab values, site names, collection dates or model suggestions are included in the forms.
3. For each case record a nonnegative best estimate for scoring, even if uncertain. Independently mark **Hold** if it should be withheld from a report. Both decisions are required. Save the completed first pass before looking at any model advice. The first-pass comparison does not depend on completing a second pass.
4. The primary measure is root mean squared error (RMSE) in mg/L on every case for the first reader estimate versus the fixed, original two-component partial least squares (PLS) fit. Each reader sees precisely the same test cases as its comparator. Also show mean absolute error (MAE), bias, largest miss, errors per case, the number held and the number of invalid model estimates. Show a version floored at zero and the original 254 nm line separately. A forced zero is a numerical comparison, never a measurement.

## Question two · the value of a suggestion

Only after the first pass has been saved, provide the suggestions file. Revisit all cases in a separately shuffled order. Half of each station's cases show the original model value and half receive an ordinary second look. Keep the first estimate visible in both conditions. A negative estimate appears with a warning. The reader records another estimate and an independent report or hold decision. A reader can keep the first answer.

For a completed second pass, compare the decrease in absolute error in each condition. Report the difference in improvement between those shown a suggestion and those simply reconsidered. A positive number favors assistance. Assignment is generated without lab values and stored in the response. Cases from each station are equally split. Show counts of helpful changes, harmful changes and unchanged errors. The control estimates the benefit of a second look. Readers may learn during the exercise, and assignment remains visible to an analyst inspecting files. There is no tamper-proof or double-blind claim.

## Group summaries

Group summaries were added before collecting human responses. They describe each form and exposure status separately. Keep only one session per participant. A session with multiple compatible saves counts once, using the longest saved second pass. Conflicting saves stop the comparison. A complete first pass remains eligible when the second pass is missing or incomplete. Take the median first-pass RMSE across sessions and report the number above, below and tied with the original PLS error. Ties allow 10⁻¹⁰ mg/L numerical tolerance. For the optional second analysis, take the median paired difference in improvement among completed second passes and show that denominator. Use these summaries for description only.

## Interpretation

Score each completed reader separately. Repeated readers, stations along the same brook and samples from the same date are related. Do not count readers × spectra as independent sites or declare a population winner. Hold flags never remove inconvenient estimates from the primary score. Comparisons on a subset must include coverage and use the same subset for both methods. Reusing training banks or previously seen answers can bias a comparison. File checks detect ordinary mix-ups. They cannot prove who participated, whether a measurement was recognized or whether the protocol was followed.

A specialist could bring field knowledge, sample appearance or instrument context to a real decision. This exercise deliberately isolates spectrum interpretation. It tests one numerical property of water. It does not ask the reader to identify unknown chemicals or certify physical hardware.
