_STORE = {}

def set_df(df):
    _STORE['df'] = df

def get_df():
    return _STORE.get('df')

def clear():
    _STORE.clear()
