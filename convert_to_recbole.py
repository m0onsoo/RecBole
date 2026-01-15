import pandas as pd
import os

def convert_ml_latest_small():
    """ml-latest-small (CSV 형식) 데이터 변환"""
    print("🔄 ml-latest-small 데이터 변환 시작...")

    # 1. Ratings 변환 (.inter)
    # user_id:token, item_id:token, rating:float, timestamp:float 형태로 헤더 변경
    ratings = pd.read_csv('../ml-latest-small/ratings.csv')
    inter_df = ratings.rename(columns={
        'userId': 'user_id:token',
        'movieId': 'item_id:token',
        'rating': 'rating:float',
        'timestamp': 'timestamp:float'
    })
    
    # RecBole은 보통 tab(\t) 분리자를 선호합니다.
    os.makedirs('./dataset/ml-1m-latest', exist_ok=True)
    inter_df.to_csv('./dataset/ml-1m-latest/ml-latest-small.inter', sep='\t', index=False)
    print("✅ ml-latest-small.inter 생성 완료")

    # 2. Movies 변환 (.item)
    # Genres의 구분자 '|'를 공백 ' '으로 바꿔서 토큰 시퀀스(token_seq)로 인식하게 함
    movies = pd.read_csv('../ml-latest-small/movies.csv')
    movies['genres'] = movies['genres'].str.replace('|', ' ')
    
    item_df = movies.rename(columns={
        'movieId': 'item_id:token',
        'title': 'movie_title:token_seq',
        'genres': 'genres:token_seq'
    })
    
    item_df.to_csv('./dataset/ml-1m-latest/ml-latest-small.item', sep='\t', index=False)
    print("✅ ml-latest-small.item 생성 완료")

def convert_ml_1m():
    """ml-1m (.dat 형식) 데이터 변환"""
    print("🔄 ml-1m 데이터 변환 시작...")
    
    # 출력 디렉토리 생성
    os.makedirs('./dataset/ml-1m', exist_ok=True)
    
    # 1. Ratings 변환 (.inter)
    # UserID::MovieID::Rating::Timestamp 형식
    ratings = pd.read_csv('../benchmark/ml-1m/ratings.dat', sep='::', 
                         names=['user_id', 'item_id', 'rating', 'timestamp'],
                         engine='python')
    inter_df = ratings.rename(columns={
        'user_id': 'user_id:token',
        'item_id': 'item_id:token',
        'rating': 'rating:float',
        'timestamp': 'timestamp:float'
    })
    inter_df.to_csv('./dataset/ml-1m/ml-1m.inter', sep='\t', index=False)
    print("✅ ml-1m.inter 생성 완료")
    
    # 2. Movies 변환 (.item)
    # MovieID::Title::Genres 형식 (Genres는 |로 구분)
    movies = pd.read_csv('../benchmark/ml-1m/movies.dat', sep='::',
                        names=['item_id', 'title', 'genres'],
                        engine='python', encoding='latin-1')
    # Genres의 구분자 '|'를 공백 ' '으로 바꿔서 토큰 시퀀스(token_seq)로 인식하게 함
    movies['genres'] = movies['genres'].str.replace('|', ' ')
    
    item_df = movies.rename(columns={
        'item_id': 'item_id:token',
        'title': 'movie_title:token_seq',
        'genres': 'genres:token_seq'
    })
    item_df.to_csv('./dataset/ml-1m/ml-1m.item', sep='\t', index=False)
    print("✅ ml-1m.item 생성 완료")
    
    # 3. Users 변환 (.user)
    # UserID::Gender::Age::Occupation::Zip-code 형식
    users = pd.read_csv('../benchmark/ml-1m/users.dat', sep='::',
                       names=['user_id', 'gender', 'age', 'occupation', 'zip_code'],
                       engine='python')
    user_df = users.rename(columns={
        'user_id': 'user_id:token',
        'gender': 'gender:token',
        'age': 'age:token',
        'occupation': 'occupation:token',
        'zip_code': 'zip_code:token'
    })
    user_df.to_csv('./dataset/ml-1m/ml-1m.user', sep='\t', index=False)
    print("✅ ml-1m.user 생성 완료")

def convert_data():
    """모든 데이터 변환 실행"""
    # convert_ml_latest_small()
    print()
    convert_ml_1m()
    print("\n🎉 모든 데이터 변환 완료!")

if __name__ == "__main__":
    convert_data()