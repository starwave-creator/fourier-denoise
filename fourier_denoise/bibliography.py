"""The 23 references of the technical report, as BibTeX entries (IEEEtran.bst).

The bibliographic data (authors, venue, volume, pages, DOI) were checked
against the primary sources in an external audit of version 1.1 (December
2026); a DOI is given wherever the publisher assigns one. Journal and
conference names are abbreviated as in IEEE style. IEEEtran.bst does not
print the `doi` field, so the DOI is also given in `note`.
"""

from __future__ import annotations

CVPR = "Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)"
CVPR_CVF = "Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)"
CVPR_2005 = "Proc. IEEE Comput. Soc. Conf. Comput. Vis. Pattern Recognit. (CVPR)"
TIP = "IEEE Trans. Image Process."

# (key, entry type, fields) in the order of the report's former reference list.
ENTRIES = [
    ("sid", "inproceedings", {"author": "C. Chen and Q. Chen and J. Xu and V. Koltun", "title": "Learning to see in the dark",
                              "booktitle": CVPR_CVF, "year": "2018", "pages": "3291--3300", "doi": "10.1109/CVPR.2018.00347"}),
    ("wiener", "book", {"author": "N. Wiener",
                        "title": "Extrapolation, Interpolation, and Smoothing of Stationary Time Series: With Engineering Applications",
                        "publisher": "MIT Press", "address": "Cambridge, MA, USA", "year": "1949",
                        "doi": "10.7551/mitpress/2946.001.0001"}),
    ("gonzalez", "book", {"author": "R. C. Gonzalez and R. E. Woods", "title": "Digital Image Processing", "edition": "4th",
                          "publisher": "Pearson", "address": "New York, NY, USA", "year": "2018"}),
    ("butterworth", "article", {"author": "S. Butterworth", "title": "On the theory of filter amplifiers", "journal": "Experimental Wireless {\\&} The Wireless Engineer",
                                "volume": "7", "number": "85", "pages": "536--541", "month": "oct", "year": "1930"}),
    ("cooley", "article", {"author": "J. W. Cooley and J. W. Tukey", "title": "An algorithm for the machine calculation of complex {F}ourier series",
                           "journal": "Math. Comput.", "volume": "19", "number": "90", "pages": "297--301", "year": "1965",
                           "doi": "10.1090/S0025-5718-1965-0178586-1"}),
    ("foi2008", "article", {"author": "A. Foi and M. Trimeche and V. Katkovnik and K. Egiazarian",
                            "title": "Practical {P}oissonian-{G}aussian noise modeling and fitting for single-image raw-data",
                            "journal": TIP, "volume": "17", "number": "10", "pages": "1737--1754", "month": "oct", "year": "2008",
                            "doi": "10.1109/TIP.2008.2001399"}),
    ("wei", "inproceedings", {"author": "K. Wei and Y. Fu and J. Yang and H. Huang",
                              "title": "A physics-based noise formation model for extreme low-light raw denoising",
                              "booktitle": CVPR_CVF, "year": "2020", "pages": "2755--2764",
                              "doi": "10.1109/CVPR42600.2020.00283"}),
    ("anscombe", "article", {"author": "F. J. Anscombe", "title": "The transformation of {P}oisson, binomial and negative-binomial data",
                             "journal": "Biometrika", "volume": "35", "number": "3/4", "pages": "246--254", "year": "1948",
                             "doi": "10.1093/biomet/35.3-4.246"}),
    ("murtagh", "article", {"author": "F. Murtagh and J.-L. Starck and A. Bijaoui",
                            "title": "Image restoration with noise suppression using a multiresolution support",
                            "journal": "Astron. Astrophys. Suppl. Ser.", "volume": "112", "pages": "179--189", "year": "1995"}),
    ("makitalo", "article", {"author": "M. M{\\\"a}kitalo and A. Foi",
                             "title": "Optimal inversion of the generalized {A}nscombe transformation for {P}oisson-{G}aussian noise",
                             "journal": TIP, "volume": "22", "number": "1", "pages": "91--103", "month": "jan", "year": "2013",
                             "doi": "10.1109/TIP.2012.2202675"}),
    ("buades", "inproceedings", {"author": "A. Buades and B. Coll and J.-M. Morel", "title": "A non-local algorithm for image denoising",
                                 "booktitle": CVPR_2005, "year": "2005", "volume": "2", "pages": "60--65", "doi": "10.1109/CVPR.2005.38"}),
    ("daubechies", "article", {"author": "I. Daubechies", "title": "Orthonormal bases of compactly supported wavelets",
                               "journal": "Commun. Pure Appl. Math.", "volume": "41", "number": "7", "pages": "909--996", "year": "1988",
                               "doi": "10.1002/cpa.3160410705"}),
    ("chang", "article", {"author": "S. G. Chang and B. Yu and M. Vetterli",
                          "title": "Adaptive wavelet thresholding for image denoising and compression",
                          "journal": TIP, "volume": "9", "number": "9", "pages": "1532--1546", "month": "sep", "year": "2000",
                          "doi": "10.1109/83.862633"}),
    ("bm3d", "article", {"author": "K. Dabov and A. Foi and V. Katkovnik and K. Egiazarian",
                         "title": "Image denoising by sparse {3-D} transform-domain collaborative filtering",
                         "journal": TIP, "volume": "16", "number": "8", "pages": "2080--2095", "month": "aug", "year": "2007",
                         "doi": "10.1109/TIP.2007.901238"}),
    ("stein", "article", {"author": "C. M. Stein", "title": "Estimation of the mean of a multivariate normal distribution",
                          "journal": "Ann. Statist.", "volume": "9", "number": "6", "pages": "1135--1151", "year": "1981",
                          "doi": "10.1214/aos/1176345632"}),
    ("ramani", "article", {"author": "S. Ramani and T. Blu and M. Unser",
                           "title": "{M}onte-{C}arlo {SURE}: A black-box optimization of regularization parameters for general denoising algorithms",
                           "journal": TIP, "volume": "17", "number": "9", "pages": "1540--1554", "month": "sep", "year": "2008",
                           "doi": "10.1109/TIP.2008.2001404"}),
    ("ssim", "article", {"author": "Z. Wang and A. C. Bovik and H. R. Sheikh and E. P. Simoncelli",
                         "title": "Image quality assessment: From error visibility to structural similarity",
                         "journal": TIP, "volume": "13", "number": "4", "pages": "600--612", "month": "apr", "year": "2004",
                         "doi": "10.1109/TIP.2003.819861"}),
    ("wilcoxon", "article", {"author": "F. Wilcoxon", "title": "Individual comparisons by ranking methods", "journal": "Biometrics Bull.",
                             "volume": "1", "number": "6", "pages": "80--83", "year": "1945", "doi": "10.2307/3001968"}),
    ("holm", "article", {"author": "S. Holm", "title": "A simple sequentially rejective multiple test procedure", "journal": "Scand. J. Statist.",
                         "volume": "6", "number": "2", "pages": "65--70", "year": "1979"}),
    ("davison", "book", {"author": "A. C. Davison and D. V. Hinkley", "title": "Bootstrap Methods and Their Application",
                         "publisher": "Cambridge Univ. Press", "address": "Cambridge, U.K.", "year": "1997", "doi": "10.1017/CBO9780511802843"}),
    # Two-sample Kolmogorov-Smirnov test (the study compares two samples; the former one-sample reference was replaced).
    ("smirnov", "article", {"author": "N. Smirnov", "title": "Table for estimating the goodness of fit of empirical distributions",
                            "journal": "Ann. Math. Statist.", "volume": "19", "number": "2", "pages": "279--281", "year": "1948",
                            "doi": "10.1214/aoms/1177730256"}),
    ("brooks", "inproceedings", {"author": "T. Brooks and B. Mildenhall and T. Xue and J. Chen and D. Sharlet and J. T. Barron",
                                 "title": "Unprocessing images for learned raw denoising", "booktitle": CVPR_CVF, "year": "2019",
                                 "pages": "11028--11037", "doi": "10.1109/CVPR.2019.01129"}),
    ("sidd", "inproceedings", {"author": "A. Abdelhamed and S. Lin and M. S. Brown", "title": "A high-quality denoising dataset for smartphone cameras",
                               "booktitle": CVPR_CVF, "year": "2018", "pages": "1692--1700", "doi": "10.1109/CVPR.2018.00182"}),
]

KEYS = [k for k, _, _ in ENTRIES]
FIELD_ORDER = ("author", "title", "journal", "booktitle", "edition", "publisher", "address", "volume", "number", "pages", "month", "year", "doi", "note")
MONTHS = {"jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"}


def bibtex() -> str:
    out = ["% References of the technical report (IEEEtran.bst). Written by fourier_denoise/report_tex.py; do not edit by hand.", ""]
    for key, kind, fields in ENTRIES:
        f = dict(fields)
        if "doi" in f:
            f["note"] = f"doi: {f['doi']}"
        lines = [f"@{kind}{{{key},"]
        for name in FIELD_ORDER:
            if name not in f:
                continue
            value = f[name]
            lines.append(f"  {name} = {value}," if name == "month" and value in MONTHS else f"  {name} = {{{value}}},")
        lines[-1] = lines[-1].rstrip(",")
        lines.append("}")
        out.append("\n".join(lines))
        out.append("")
    return "\n".join(out)


# Entries without a DOI: works whose publisher assigns none (checked in the audit; no data is invented).
MISSING_DOI = sorted(k for k, _, f in ENTRIES if "doi" not in f)
