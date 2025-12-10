import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.sql.window import Window

DATA_DIR = "./imdb-data/"
RESULTS_DIR = "./imdb-results/"

spark = SparkSession.builder \
    .appName("IMDB_ETL_Lab6") \
    .master("local[*]") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

schema_akas = T.StructType([
    T.StructField("titleId", T.StringType(), True),
    T.StructField("ordering", T.IntegerType(), True),
    T.StructField("title", T.StringType(), True),
    T.StructField("region", T.StringType(), True),
    T.StructField("language", T.StringType(), True),
    T.StructField("types", T.StringType(), True),
    T.StructField("attributes", T.StringType(), True),
    T.StructField("isOriginalTitle", T.IntegerType(), True)
])

schema_name_basics = T.StructType([
    T.StructField("nconst", T.StringType(), True),
    T.StructField("primaryName", T.StringType(), True),
    T.StructField("birthYear", T.IntegerType(), True),
    T.StructField("deathYear", T.IntegerType(), True),
    T.StructField("primaryProfession", T.StringType(), True),
    T.StructField("knownForTitles", T.StringType(), True)
])

schema_title_basics = T.StructType([
    T.StructField("tconst", T.StringType(), True),
    T.StructField("titleType", T.StringType(), True),
    T.StructField("primaryTitle", T.StringType(), True),
    T.StructField("originalTitle", T.StringType(), True),
    T.StructField("isAdult", T.IntegerType(), True),
    T.StructField("startYear", T.IntegerType(), True),
    T.StructField("endYear", T.IntegerType(), True),
    T.StructField("runtimeMinutes", T.IntegerType(), True),
    T.StructField("genres", T.StringType(), True)
])

schema_principals = T.StructType([
    T.StructField("tconst", T.StringType(), True),
    T.StructField("ordering", T.IntegerType(), True),
    T.StructField("nconst", T.StringType(), True),
    T.StructField("category", T.StringType(), True),
    T.StructField("job", T.StringType(), True),
    T.StructField("characters", T.StringType(), True)
])

schema_episode = T.StructType([
    T.StructField("tconst", T.StringType(), True),
    T.StructField("parentTconst", T.StringType(), True),
    T.StructField("seasonNumber", T.IntegerType(), True),
    T.StructField("episodeNumber", T.IntegerType(), True)
])

schema_ratings = T.StructType([
    T.StructField("tconst", T.StringType(), True),
    T.StructField("averageRating", T.FloatType(), True),
    T.StructField("numVotes", T.IntegerType(), True)
])

def read_data(file_name, schema):
    path = os.path.join(DATA_DIR, file_name)
    print(f"📂 Reading {file_name}...")
    if not os.path.exists(path):
        print(f"❌ ERROR: File not found: {path}")
        if os.path.exists(path + ".gz"):
             path = path + ".gz"
             print(f"✅ Found compressed file: {path}")
        else:
             raise FileNotFoundError(f"Файл не знайдено: {path}")

    return spark.read.csv(
        path,
        schema=schema,
        header=True,
        sep=r'\t',
        nullValue=r'\N'
    )

def write_data(df, task_name):
    output_path = os.path.join(RESULTS_DIR, task_name)
    print(f"💾 Saving {task_name}...")
    df.coalesce(1).write.csv(output_path, header=True, sep='\t', mode='overwrite')
    print(f"✅ Saved.\n")


# Task 1
print("--- Task 1 ---")
akas_df = read_data('title.akas.tsv', schema_akas)
task1 = akas_df.filter(F.col("region") == "UA").select("titleId", "title", "region")
task1.show(5)
write_data(task1, "task1_ua_titles")

# Task 2
print("--- Task 2 ---")
names_df = read_data('name.basics.tsv', schema_name_basics)
task2 = names_df.filter((F.col("birthYear") >= 1801) & (F.col("birthYear") <= 1900)) \
                .select("primaryName", "birthYear", "primaryProfession")
task2.show(5)
write_data(task2, "task2_people_19th_century")

# Task 3
print("--- Task 3 ---")
basics_df = read_data('title.basics.tsv', schema_title_basics)
task3 = basics_df.filter((F.col("titleType") == "movie") & (F.col("runtimeMinutes") > 120)) \
                 .select("tconst", "primaryTitle", "runtimeMinutes")
task3.show(5)
write_data(task3, "task3_long_movies")

# Task 4
print("--- Task 4 ---")
principals_df = read_data('title.principals.tsv', schema_principals)
task4 = principals_df.filter(F.col("category").isin("actor", "actress")) \
    .join(names_df, "nconst") \
    .join(basics_df, "tconst") \
    .select(names_df.primaryName.alias("Actor"), basics_df.primaryTitle.alias("Movie"), principals_df.characters)
task4.show(5, truncate=False)
write_data(task4, "task4_actors_movies")

# Task 5
print("--- Task 5 ---")
adult_titles = basics_df.filter(F.col("isAdult") == 1).select("tconst")
task5 = adult_titles.join(akas_df, adult_titles.tconst == akas_df.titleId) \
    .filter(F.col("region").isNotNull()) \
    .groupBy("region").count() \
    .orderBy(F.col("count").desc()) \
    .limit(100)
task5.show(10)
write_data(task5, "task5_top_adult_regions")

# Task 6
print("--- Task 6 ---")
episode_df = read_data('title.episode.tsv', schema_episode)
series_counts = episode_df.groupBy("parentTconst").count().withColumnRenamed("count", "totalEpisodes")
task6 = series_counts.join(basics_df, series_counts.parentTconst == basics_df.tconst) \
    .select("primaryTitle", "totalEpisodes") \
    .orderBy(F.col("totalEpisodes").desc()) \
    .limit(50)
task6.show(5)
write_data(task6, "task6_top_series")

# Task 7
print("--- Task 7 ---")
ratings_df = read_data('title.ratings.tsv', schema_ratings)
movies = basics_df.filter(F.col("titleType") == "movie").filter(F.col("startYear").isNotNull()) \
    .withColumn("decade", (F.floor(F.col("startYear") / 10) * 10).cast("integer")) \
    .join(ratings_df, "tconst")
w_decade = Window.partitionBy("decade").orderBy(F.col("averageRating").desc(), F.col("numVotes").desc())
task7 = movies.withColumn("rank", F.row_number().over(w_decade)) \
    .filter(F.col("rank") <= 10) \
    .select("decade", "rank", "primaryTitle", "averageRating", "numVotes") \
    .orderBy("decade", "rank")
task7.show(10)
write_data(task7, "task7_top_per_decade")

# Task 8
print("--- Task 8 ---")
movies_exploded = movies.withColumn("genre", F.explode(F.split(F.col("genres"), ",")))
w_genre = Window.partitionBy("genre").orderBy(F.col("averageRating").desc(), F.col("numVotes").desc())
task8 = movies_exploded.withColumn("rank", F.row_number().over(w_genre)) \
    .filter(F.col("rank") <= 10) \
    .select("genre", "rank", "primaryTitle", "averageRating") \
    .orderBy("genre", "rank")
task8.show(10)
write_data(task8, "task8_top_per_genre")

spark.stop()