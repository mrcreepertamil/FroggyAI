# FroggyImage training data

Put training images in this folder. Supported formats: PNG, JPG, JPEG and WebP.
For each image, optionally add a text file with the same filename and a .txt
extension containing its caption.

Example:

    data/
      green_frog.png
      green_frog.txt
      mountain_sunset.jpg
      mountain_sunset.txt

Use images you created, licensed images, or images whose terms explicitly allow
this use. Keep source and license records. Do not include private photographs
or personal information without permission.

The starter trainer resizes images to 64x64. A tiny dataset is only useful for
testing that the training loop runs; it will not produce a capable general
image generator.
