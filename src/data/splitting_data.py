import numpy as np
import random as random


def get_one_split(X,y,size=2):   
    patients = list(range(1,27))
    i1 = np.random.choice(patients[:13],size)
    i2 = np.random.choice(patients[13:],size)
    test_patients = np.concatenate([i1,i2]).tolist()
    train_patients =[ i for i in patients if i not in test_patients]
    particion = 320

    X_train = []
    y_train = []
    X_test = []
    y_test = []
 

    for n in train_patients:
        X_train.append(X[particion*(n-1):particion*n,:,:])
        y_train.append(y[particion*(n-1):particion*n])
    
    ###############################EN DADO CASO DE NECESITAR QUITAR EL AUMENTO DE DATOS EN X_TEST, editar aca
    for n in test_patients:
        X_test.append(X[particion*(n-1):particion*n,:,:])
        y_test.append(y[particion*(n-1):particion*n])
    

    X_train = np.concatenate(X_train,axis=0)
    y_train = np.concatenate(y_train,axis=0)    
    X_test = np.concatenate(X_test,axis=0)
    y_test = np.concatenate(y_test,axis=0)
    
    return X_train, X_test, y_train, y_test


def get_LOO_tuples(X,y,pacientes):
    #Son 26 pacientes, entonces hay 8320/26 = 320 observaciones por paciente

    train_tuples = []
    test_tuples = []
    particion = int(X.shape[0]/pacientes)
    
    for n in range(1,27):
        X_test = X[particion*(n-1):particion*n,:,:]
        y_test = y[particion*(n-1):particion*n]
    
        X_train_1 = X[:particion*(n-1),:,:]
        X_train_2 = X[particion*n:,:,:]
        X_train = np.concatenate([X_train_1,X_train_2],axis = 0)
    
        y_train_1 = y[:particion*(n-1)]
        y_train_2 = y[particion*n:]
        y_train = np.concatenate([y_train_1,y_train_2],axis = 0)
    
        train_tup = (X_train,y_train)
        test_tup = (X_test,y_test)
    
        train_tuples.append(train_tup)
        test_tuples.append(test_tup)
    
    
    return train_tuples, test_tuples


def get_5kf_fold_partitions(seed):
    """
    Generate a dictionary of partitions for each fold from a list of patients, where each partition
    contains 5 patients (fold5 has 6 patients), and each partition has a minimum of 2 patients from each 
    class to be balanced (Parkinson or Control).

    Args:
        seed (int): The seed used to ensure reproducibility of the results.

    Returns:
        dict: A dictionary containing the partitions for each fold.
    """
    parkinson_patients = [f"P{index}" for index in range(13)]
    control_patients = [f"C{index}" for index in range(13)]
    
    all_patients_static = parkinson_patients + control_patients
    all_patients_left = all_patients_static
    
    folds_dict = {}
    for i in range(1, 5):
        test_set = get_balanced_5fold_subset(all_patients_left, seed=seed)
        folds_dict[f"fold_{i}_(train,test)"] = ([p for p in all_patients_static if p not in test_set],test_set)
        #folds_dict[f"fold_{i}_train"] = [p for p in all_patients_static if p not in test_set]
        all_patients_left = [p for p in all_patients_left if p not in test_set]
        seed += 1

    folds_dict["fold_5_(train,test)"] = ([p for p in parkinson_patients + control_patients if p not in all_patients_left],all_patients_left)
    #folds_dict["fold_5_train"] = [p for p in parkinson_patients + control_patients if p not in all_patients_left]
    return folds_dict



def get_balanced_5fold_subset(input_list, seed):
    """
    Returns a list of 5 unique elements randomly selected from input_list, with at least 2 elements from
    each class (Parkinson or control).
    """
    random_seed = seed
    subset_found = False
    while not subset_found:
        c_count, p_count = 0, 0
        subset = []
        for element in get_unique_random_subset(input_list = input_list, 
                                                num_elements = 5,     
                                                random_seed = random_seed):
            if "C" in element:
                c_count += 1
            else:
                p_count += 1
            subset.append(element)
        if c_count >= 2 and p_count >= 2:
            subset_found = True
        else:
            random_seed += 1
    return subset

def get_unique_random_subset(input_list, num_elements, random_seed=None):
    """
    Returns a sorted list of num_elements unique elements randomly selected from input_list.
    """
    subset_found = False
    while not subset_found:  
        if random_seed is not None:
            random.seed(random_seed)
            random_subset = sorted(random.sample(input_list, num_elements)) # get a random subset of size num_element
        else:
            random_subset = sorted(random.sample(input_list, num_elements))
        if len(set(random_subset)) == num_elements:
            subset_found = True
    return random_subset

#Lista para obtener los indices de inicio
def get_indexes(patients_list):
    """
    Obtiene una lista de tuplas correspondiente a los indices de los elementos de esta en el dataset estatico
    original para la posterior obtencion y concatenacion de los datos con estos indices correspondientes
    """
    
    idxs = []
    for i, el in enumerate(patients_list):
        if el[0] == "P":
            start = 4160 + int(el[1:])*320
            end = start + 320
        else:
            start = int(el[1:])*320
            end = start + 320
        
        idxs.append((start,end))
    return idxs

def get_5kfold_tuples(X,y,seed=13):
    """
    Only works with a 8320 element dataset, with  binary classes
    The first 4160 are 0 and the other are 1
    """
    folds = get_5kf_fold_partitions(seed=seed)

    train_tuples, test_tuples = [], []
    for key in folds: 
        train_list, test_list = folds[key]
    
        idxs_train = get_indexes(train_list) 
        idxs_test = get_indexes(test_list)
    
        X_train, y_train = [X[i:f,:,:] for i,f in idxs_train], [y[i:f] for i,f in idxs_train]
        X_test, y_test = [X[i:f,:,:] for i,f in idxs_test], [y[i:f] for i,f in idxs_test]
    
        X_train = np.concatenate(X_train,axis = 0)
        y_train = np.concatenate(y_train,axis = 0)
    
        X_test = np.concatenate(X_test,axis = 0)
        y_test = np.concatenate(y_test,axis = 0)
    
        train_tuples.append((X_train,y_train))
        test_tuples.append((X_test,y_test))
        
    return train_tuples, test_tuples