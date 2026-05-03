# FIRE reduction test

**This folder should contain a dataset to test the FIRE data reduction with PypeIt and all the scripts using during testing and inspection.**

The obslog for the dataset can be found in:
    https://docs.google.com/spreadsheets/d/1fdtWWjJaY4JsEGmGgbA5VypqTZBsva73V8tTPALq_Gk/edit?usp=sharing


- I figured that the parameter [calibrations][[slitedges]]pad with a negative number can be used to reduce the size of the slit. In notebooks/slit_inspection.ipynb there's an inspection of this effect. I learned that it does not change the edges but sets a permanent pad parameter that is used later when deciding which pixels belong in the slit. A padding of -4 (it applies on each side) seems to be good enough. I will continue testing this.

- The tilt solution has a strong influence on the sky subtraction.

    - redux0.1: [calibrations][[tilts]]spat_order = 1, sky lines are straight lines
    - redux0.2: [calibrations][[tilts]]spat_order = 2, sky lines can be parabolas

     I created a script to compare reductions in order_inspection.py. Based on inspection I decided which orders need spat_order 1 and which ones are better with spat_order 2. Based on this inspection I ran the reductions:

    - redux0.3: [calibrations][[tilts]]spat_order = <a list with 1 or 2 depending on what's best>
    - redux0.4: [calibrations][[tilts]]spat_order = <a list with 1 or 2 depending on what's best> in the opposite order as redux0.3

    After inspection the redux0.3 reduction, it looked like it was not using the orders that I wanted so I tried inverting the order and figured out that the correct order here is "inverse echelle number", that is, start with the spat_order for order 31, and finish with order 11.

- Reduction redux0.4 seems to be a good data reduction, at least until the inspection regarding sky subtraction. Now I need to look at the 2d and 1d results.

