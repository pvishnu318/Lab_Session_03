# References — Lab Session 03 | 23CSE301

This folder contains summaries of all referenced resources used in Lab Session 03.

## References Cited

### [R1] SciPy — Minkowski Distance
- **Full Citation**: SciPy Development Team. (2023). scipy.spatial.distance.minkowski. *SciPy v1.16.2 Reference Guide*. Retrieved from https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.spatial.distance.minkowski.html
- **URL**: https://docs.scipy.org/doc//scipy-1.16.2/reference/generated/scipy.spatial.distance.minkowski.html
- **Description**: Official documentation for `scipy.spatial.distance.minkowski()`, used to validate the custom Minkowski distance implementation in Experiment A6.

---

### [R2] scikit-learn — KMeans
- **Full Citation**: Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- **URL**: https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html
- **Description**: Reference implementation of the K-Means clustering algorithm in Python's scikit-learn library.

---

### [R3] Introduction to Data Mining — Tan, Steinbach & Kumar
- **Full Citation**: Tan, P.-N., Steinbach, M., & Kumar, V. (2018). *Introduction to Data Mining* (2nd ed.). Pearson Education. Section 8.2 (K-Means Clustering).
- **ISBN**: 978-0-13-312890-1
- **Description**: Primary textbook reference for the K-Means algorithm implementation. Section 8.2 provides the algorithmic steps, convergence criterion, and worked examples of centroid-based clustering.

---

### [R4] NumPy — Array Operations
- **Full Citation**: Harris, C.R., et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362. https://doi.org/10.1038/s41586-020-2649-2
- **URL**: https://numpy.org/doc/stable/
- **Description**: NumPy reference used for numpy.dot(), numpy.linalg.norm(), numpy.mean(), numpy.std(), and numpy.histogram() — all referenced in Experiments A7–A10.

---

### [R5] Minkowski Distance — Mathematical Background
- **Full Citation**: Minkowski, H. (1910). Geometrie der Zahlen. Teubner.
- **Definition**:
  d(A, B) = ( Σᵢ |Aᵢ − Bᵢ|ᵖ )^(1/p)
  
  Special cases:
  - p=1 → Manhattan (L1) distance
  - p=2 → Euclidean (L2) distance  
  - p→∞ → Chebyshev (L∞) distance

---

### [R6] K-Means++ Initialisation
- **Full Citation**: Arthur, D., & Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. *Proceedings of the 18th Annual ACM-SIAM Symposium on Discrete Algorithms (SODA)*, 1027–1035.
- **Description**: K-means++ seeding algorithm implemented in `clustering.py::initialize_centroids()` with `method="kmeans++"`. Provides O(log k)-competitive approximation over random seeding.

---

## How to Access Full Papers

1. **[R1] & [R2]** — Free online documentation at the URLs provided above.
2. **[R3]** — Available at university library or via Pearson website.
3. **[R4]** — Open access via Nature: https://doi.org/10.1038/s41586-020-2649-2
4. **[R5]** — Historical reference; consult mathematics textbooks.
5. **[R6]** — Available via ACM Digital Library: https://dl.acm.org/doi/10.5555/1283383.1283494
