from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

DATA_DIR = Path('../data')

arcfnames = [DATA_DIR / f"fire_00{nbr}.fits" for nbr in [20, 27]]
scifnames = [DATA_DIR / f"fire_00{nbr}.fits" for nbr in [23, 26]]

arcs = [np.flip(fits.getdata(fname).T, axis=0)[4:-4, 4:-4] for fname in arcfnames]
scis = [np.flip(fits.getdata(fname).T, axis=0)[4:-4, 4:-4] for fname in scifnames]

arc = np.mean(arcs, axis=0)
sci = np.mean(scis, axis=0)

vmin_arc, vmax_arc = np.quantile(arc, (0.3, 0.7))
vmin_sci, vmax_sci = np.quantile(sci, (0.3, 0.7))

renorm_arc = ((arc - np.median(arc)) / 
              (vmax_arc - vmin_arc) *
              (vmax_sci - vmin_sci) +
              np.median(sci))

def renorm(arr, ref_arr, quantiles=(0.3, 0.7)):
    vmin_arr, vmax_arr = np.quantile(arc, (0.3, 0.7))
    vmin_ref, vmax_ref = np.quantile(ref_arr, (0.3, 0.7))
    output = ((arr - np.median(arr)) / 
              (vmax_arr - vmin_arr) *
              (vmax_ref - vmin_ref) +
              np.median(ref_arr))
    return output


plt.figure(1)
plt.clf()
plt.hist(arc.flatten(), bins=np.linspace(-100, 500, 200))
plt.hist(sci.flatten(), bins=np.linspace(-100, 500, 200))
# plt.axvline(vmin_sci)
# plt.axvline(vmax_sci)

plt.hist(renorm_arc.flatten(), bins=np.linspace(-100, 500, 200))

plt.figure(2)
plt.clf()
# plt.imshow(sci, vmin=vmin_sci, vmax=vmax_sci, origin='lower')
# plt.imshow(renorm_arc, vmin=vmin_sci, vmax=vmax_sci, origin='lower')
plt.imshow(sci+renorm_arc, vmin=vmin_sci, vmax=vmax_sci, origin='lower')

plt.show()


for arcfile in arcfnames:
    with fits.open(arcfile) as f:
        renormed_data = renorm(f[0].data, sci)
        fits.writeto(str(arcfile).replace('.fits', 'renorm.fits'),
                     renormed_data,
                     f[0].header)

