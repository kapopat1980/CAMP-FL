#!/usr/bin/env bash
# Downloads the three public datasets into data/
set -e
mkdir -p data && cd data
curl -fsSL -o shakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
curl -fsSL -o wisdm_raw.txt "https://raw.githubusercontent.com/laxmimerit/Human-Activity-Recognition-Using-Accelerometer-Data-and-CNN/master/WISDM_ar_v1.1/WISDM_ar_v1.1_raw.txt"
for s in 200K; do
  curl -fsSL -o mt_${s}_ratings.dat https://raw.githubusercontent.com/sidooms/MovieTweetings/master/snapshots/${s}/ratings.dat
  curl -fsSL -o mt_${s}_movies.dat  https://raw.githubusercontent.com/sidooms/MovieTweetings/master/snapshots/${s}/movies.dat
done
curl -fsSL -o mt_latest_ratings.dat https://raw.githubusercontent.com/sidooms/MovieTweetings/master/latest/ratings.dat
curl -fsSL -o mt_latest_movies.dat  https://raw.githubusercontent.com/sidooms/MovieTweetings/master/latest/movies.dat
sha256sum shakespeare.txt wisdm_raw.txt mt_200K_ratings.dat mt_200K_movies.dat || true
