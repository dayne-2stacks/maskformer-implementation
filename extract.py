import tarfile

if __name__ == "__main__":
    data = tarfile.TarFile("data.tar")
    data.extractall("./data")
