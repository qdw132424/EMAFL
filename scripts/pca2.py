from sklearn.decomposition import PCA


def pca(weights, components):
    pca = PCA(components)
    new_state = pca.fit_transform(weights)
    return new_state