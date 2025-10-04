import os
import time

os.mkdir("photos")

for i in range(5):
    with open(f'photos/copy{i}.txt', "w") as file:
        file.write("Your text goes here")

time.sleep(10)

os.rmdir("photos")

