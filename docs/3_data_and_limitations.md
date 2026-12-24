# Data and limitations

## CAMELYON17-WILDS

| | |
|---|---|
| Images | 455,954 patches of 96 x 96 pixels, H&E-stained lymph node sections |
| Origin | 50 slides from 5 hospitals in the Netherlands |
| Label | 1 if the central 32 x 32 pixels contain tumour |
| Class balance | About 50% per hospital, by construction |
| Licence | CC0 (public domain) |
| Download | Pinned revision on Hugging Face, the one used by the official `wilds` package |

The loader stops if the number of patches, slides or hospitals differs from the table, if a patient
appears in more than one hospital, or if a patch occurs twice.

Hospital numbers follow the dataset files (0 to 4). The WILDS paper counts from 1, so its test
hospital "5" is hospital 2 here.

## Limitations

1. **Patches, not patients.** Good patch performance does not show that a patient is staged correctly.
2. **Few patients.** Ten slides per hospital cannot support strong claims about any hospital.
3. **Artificial prevalence.** O/E and Brier describe the benchmark, not a clinic.
4. **A well-known benchmark.** Published work already shows that hospital 2 is difficult, so this is
   not a blind test. It demonstrates method, not discovery.
5. **One country and one stain type.** Other populations, scanners and laboratories are not covered.
6. **No demographic data.** Performance by age, sex or ethnicity cannot be examined.
7. **Patches of one slide can touch or overlap.** Grouping by patient handles this between sets, not
   within them.

## Extending to CT

The statistics do not depend on the image type. `extval check` accepts predictions from any binary
classifier. Use only predictions whose sharing is permitted: patient-level output from hospital
data is not public data, even without the images.
