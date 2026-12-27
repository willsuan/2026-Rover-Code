(function () {
  "use strict";
  const { title, replace, srcLink, badge, assets } = globalThis.Science;
  const paper = (name, url, study, point) =>
    `<div class="paper"><h3>${srcLink(url, name)}</h3><div><p>${study}</p><p class="take">${point}</p></div></div>`;
  globalThis.Science.research = () =>
    replace(
      title(
        "EVIDENCE & LIMITS",
        "What can a spectrum tell us?",
        "A model can estimate a defined property when the reference measurements represent the new sample. A plausible match can still be wrong.",
        badge("Research synthesis", "blue"),
      ) +
        `
   <article class="panel pad emphasis">
     <h2>Keep the measurements separate</h2>
     <p>Absorbance, reflectance and detector counts describe different measurements. Wavelength overlap cannot make them interchangeable. The sample desk displays observations without passing them into these studies.</p>
     <div class="researchgrid">
      <div><b>Absorbance · OD</b><p>Compare models for four known inorganic components on one instrument. A missing component can still fool a good fit.</p>${assets.absorbance ? '<a href="#lab/mixtures/row-49">Inspect a held-out mixture →</a>' : ""}</div>
      <div><b>Reflectance · fraction</b><p>Compare new specimens with a controlled library. A different material can look just as close to the reference.</p>${assets.minerals ? '<a href="#lab/minerals/f1-r1515">Inspect a false match →</a>' : ""}</div>
      <div><b>Intensity · counts</b><p>Review source settings and differences across positions. Natural background and optical conditions can change the signal.</p><a href="#desk">Inspect sample files →</a></div>
     </div>
   </article>
   <article class="panel pad">
     <h2>Can a database identify a mixture?</h2>
     ${paper(
       "Brown et al. · 1995",
       "https://opg.optica.org/as/abstract.cfm?uri=as-49-7-1022",
       "A guided UV–visible search of 200 reference compounds found both ingredients in 12 of 15 two-component mixtures, one in two cases and neither in one. It found all three in one of two three-component examples.",
       "Small mixtures from a defined library can be tractable. The study leaves generalization to unknown soil open.",
     )}
     ${paper(
       "Herzler et al. · 2003",
       "https://pubmed.ncbi.nlm.nih.gov/12820746/",
       "Of 2,682 separate substances in one database, only 60.4% had a unique UV spectrum under the authors’ similarity rule. Adding chromatographic retention information raised that to 84.2%.",
       "Distinct materials can look identical even before mixing. The percentages describe that library and rule. They do not measure rover accuracy.",
     )}
     ${paper(
       "Serag et al. · 2025",
       "https://www.nature.com/articles/s41598-025-89187-7",
       "Neural networks estimated concentrations of three specified ingredients from UV data. The authors report R² of 0.9997–0.9998 for 20 independently prepared validation mixtures after training on 25 mixtures.",
       "The three ingredients were specified before fitting. This tests concentration estimates within a controlled system. It cannot tell us which unknown ingredients occur in a field sample.",
     )}
   </article>
   <article class="panel pad">
     <h2>What the field studies actually tested</h2>
     ${paper(
       "Fichot et al. · 2026",
       "https://harvardforest1.fas.harvard.edu/exist/apps/datasets/showData.html?id=HF459",
       "The HF459 archive includes stream absorption curves and independent dissolved carbon results. We matched 96 readings by laboratory, station and date.",
       "In our test on 24 readings from a later year at a different brook, full-spectrum ridge lost to a 254 nm line. Partial least squares gave the lowest error of eight planned fits, but three estimates were negative. " +
         (assets.streams ? '<a href="#lab/streams">Refit on the published measurements →</a>' : ""),
     )}
     ${paper(
       "Li et al. · 2026",
       "https://soil.copernicus.org/articles/12/1307/2026/soil-12-1307-2026.html#section3",
       "A model trained on one year of forest soils faced 324 samples from different sites and a different year. In the field, R² was 0.62 for particulate organic carbon and 0.46 for mineral-associated organic carbon. Laboratory values were 0.81 and 0.35.",
       "These are defined carbon pools. The spectra covered 350–2500 nm and measured reflectance. The scores cannot establish molecular identity.",
     )}
     ${paper(
       "Tavares et al. · 2021",
       "https://www.mdpi.com/1424-8220/21/1/148",
       "A soil study using an Ocean Optics USB4000 reported R² of 0.86 and RMSE of 2.10 g/dm³ for organic matter. It combined the instrument with a second infrared spectrometer and modeled 437–2149 nm reflectance.",
       "Even the same device name can refer to a substantially different measurement. Check the full optical system and the validation split.",
     )}
     <details id="opticalPapers"><summary>Seven more studies on water, optical interference and soil</summary>
     ${paper(
       "Avagyan et al. · 2014",
       "https://pure.mpg.de/rest/items/item_2044972_2/component/file_2044971/content#page=7",
       "Surface and soil water from one boreal mire complex. On 41 held-out samples, dissolved organic carbon prediction error was 2.43 mg/L for stepwise regression, 2.80 for partial least squares and 13.9 for principal-component regression. The last method had only 0.36 mg/L training error.",
       "A narrow target can work. Fit on the training set tells us little about a new sample.",
     )}
     ${paper(
       "Yeshno et al. · 2021",
       "https://hess.copernicus.org/articles/25/2159/2021/",
       "Fluorescence in soil water was related to dissolved organic carbon. Different fields required their own calibration curves. A strong fit within a field did not establish accuracy on a new field.",
       "Natural material can fluoresce in the same broad region as a signal of interest. A peak alone cannot establish its cause.",
     )}
     ${paper(
       "Downing et al. · 2012",
       "https://ca.water.usgs.gov/pubs/2012/DowningEtAl2012.pdf",
       "Four sensors and river observations showed that suspended particles, dissolved material and temperature changed fluorescence readings.",
       "Preserve the raw signal and context. The interference measurements come from water. Rover corrections would need separate evidence.",
     )}
     ${paper(
       "Päkkilä et al. · 2026",
       "https://doi.org/10.1016/j.ecoleng.2026.107953",
       "The authors studied runoff and porewater in eight Finnish peatlands. Their public data include UV absorbance and independent laboratory carbon concentrations.",
       "Our reanalysis found that changing the type of water changed which model worked best. " +
         (assets.water ? '<a href="#lab/water">Inspect 984 held-out predictions →</a>' : ""),
     )}
     ${paper(
       "Murphy · 2025",
       "https://research.chalmers.se/publication/547845/file/547845_Fulltext.pdf#page=10",
       "An analysis of nine inland-water datasets found that a global UV-based dissolved-carbon model gave negative R² for the Congo dataset of 135 samples.",
       "Strong aggregate results can hide a failure at a particular site.",
     )}
     ${paper(
       "Oberholzer et al. · 2024",
       "https://soil.copernicus.org/articles/10/231/2024/",
       "Visible and near-infrared spectra of soil from six Swiss fields showed that high carbonate content could obscure spectral information about organic carbon.",
       "Soil organic carbon in g/kg and dissolved carbon in mg/L require different reference values. " +
         (assets.soil ? '<a href="#lab/fields">Our separate field test →</a>' : ""),
     )}
     ${paper(
       "Sadrian et al. · 2022",
       "https://amt.copernicus.org/articles/15/3053/2022/amt-15-3053-2022.html",
       "In natural mineral dust, some important distinguishing features were in the shortwave infrared. Reflectance and X-ray diffraction supplied complementary information.",
       "A more complex classifier cannot recover spectral features the instrument never observed.",
     )}
     </details>
   </article>
   <article class="panel pad">
     <h2>Where our models failed</h2>
     <p>In a separate USGS check of ten physical mineral mixtures, a three-name shortlist recovered 15 of 24 listed components using visible wavelengths. Removing references related to the source material reduced recovery to zero. Eight target occurrences then lacked any reference for their mineral. The other 16 were missed too. On nine natural samples, simple angle matching recovered five of 18 named components. The more elaborate local method recovered one.</p>
     <p>In an exploratory transfer to a different instrument family, a conservative ridge classifier accepted only four of 20 known specimens. The four accepted labels were correct. The other 16 received no label.</p>
     <p>A separate quality model caught 71.0% of simulated trace faults but flagged 18.6% of unfamiliar clean signals. It stays out of the sample workflow. This test used synthetic numerical signals.</p>
     <p class="credit">${srcLink("https://www.usgs.gov/data/usgs-spectral-library-version-7-data", "USGS Spectral Library v7")} · Results above are independent analyses. Detailed splits, negative results and tests are in the study notes.</p>
   </article>
   <article class="panel pad">
     <h2>Would people do better?</h2>
     <p>In a test on 192 rocks, one expert recognized 24 of 92 samples containing carbonate and made one false call. An algorithm found 38 with three false calls. The same expert had judged the reference labels from rock descriptions. This comparison used infrared reflectance, so its scores cannot predict how well our team will interpret water spectra. ${srcLink("https://www.cmu.edu/dietrich/philosophy/docs/glymour/ramseyetal2002.pdf#page=12", "Ramsey et al. · Table 4")}</p>
     <p>Our offline exercise asks readers to estimate carbon, flag results they would hold, then revisit cases with or without a suggestion. We have no reader scores yet. Compare errors on the same cases and count what each reader would report.</p>
   </article>
   <article class="panel pad">
     <h2>What would change the decision?</h2>
     <ol class="criteria">
       <li><b>Pick a measurable quantity.</b> Record its units, an independent reference value and an error margin the Science team can use.</li>
       <li><b>Collect comparable records.</b> Keep material identity, instrument configuration, site, session and source files together. Hold back every reading of a test sample, even if its height or filename changed.</li>
       <li><b>Try a simple baseline first.</b> Compare it with a learned model on the same unseen sites, sessions and outside materials. Show false matches and refusals together.</li>
       <li><b>Keep interpretation with Science.</b> Report uncertainty, maintain access to every raw measurement, and make no claim of life or unique molecular identity from these curves.</li>
     </ol>
   </article>`,
    );
})();
