/**
*	k-NN
*
*	Versions
*	- v1.0, January 2025 (from previous versions)
*
*	by Joo MP Cardoso
*	Email: jmpc@fe.up.pt
*
*	SPeCS, FEUP.DEI, University of Porto, Portugal
*/

#include <math.h>
#include "knn.h"
#include "params.h"

/*
 * TOPK_IMPL controls how the k nearest neighbors are selected.
 * 0: original partial selection-sort over the full dist_points[] array (baseline)
 * 1: insertion-based maintenance of a sorted top-k list in dist_points[0..k-1] (still stores all distances)
 * 2: streaming top-k insertion directly into best_points[] (avoids storing all distances)
 */
#ifndef TOPK_IMPL
#define TOPK_IMPL 0
#endif


#if SPECIALIZED == 1 && K == 3
#define SWAP(a,b,c) c = a; a = b; b = c;  

/**
*  Get the 3 nearest points.
*  This version stores the 3 nearest points in the first 3 positions of dist_point
*/
void select_3_nearest(BestPoint *dist_points, int num_points) {

    DATA_TYPE md1, md2, md3, mdaux;
    int di1, di2, di3, diaux;

	md1 = dist_points[0].distance;
	di1 = 0;
	md2 = dist_points[1].distance;
	di2 = 1;
	md3 = dist_points[2].distance;
	di3 = 2;
	
	if(md1 > md2) {
		SWAP(md1, md2, mdaux);
		SWAP(di1, di2, diaux);
	} 
	if(md2 > md3) {
		SWAP(md2, md3, mdaux);
		SWAP(di2, di3, diaux);
	}
	if(md1 > md2) {
		SWAP(md1, md2, mdaux);
		SWAP(di1, di2, diaux);
	}
		
	for(int i = 3; i < num_points; i++) {
		mdaux = dist_points[i].distance;
		diaux = i;
		
		if(mdaux < md1) {
			md3 = md2; di3 = di2;
			md2 = md1; di2 = di1;
			md1 = mdaux; di1 = diaux;
		} else if(mdaux < md2) {
			md3 = md2; di3 = di2;
			md2 = mdaux; di2 = diaux;
		} else if(mdaux < md3) {
			md3 = mdaux; di3 = diaux;
		}
	}
            
	dist_points[0].distance = dist_points[di1].distance;
	dist_points[0].classification_id = dist_points[di1].classification_id;
	
	dist_points[1].distance = dist_points[di2].distance;
	dist_points[1].classification_id = dist_points[di2].classification_id;
	
	dist_points[2].distance = dist_points[di3].distance;
	dist_points[2].classification_id = dist_points[di3].classification_id;
}

/*
*	Classify using the 3 nearest neighbors identified by the get_3_NN
*	function. The classification uses plurality voting.
*
*	Note: it assumes that classes are identified from 0 to num_classes - 1.
*/
CLASS_ID_TYPE plurality_voting_3(BestPoint *best_points) {

	CLASS_ID_TYPE ids0 = best_points[0].classification_id;
    CLASS_ID_TYPE ids1 = best_points[1].classification_id;
    CLASS_ID_TYPE ids2 = best_points[2].classification_id;
	
	CLASS_ID_TYPE classification_id = ids0; // assuming they are sorted then the first one is the class
		
    if(ids0 == ids2)
        classification_id = ids0;
    else if(ids1 == ids2)
        classification_id = ids1;
	
    return classification_id;
}

void copy_3_nearest(BestPoint *dist_points, BestPoint *best_points) {
    best_points[0].classification_id = dist_points[0].classification_id;
    best_points[0].distance = dist_points[0].distance;
	
    best_points[1].classification_id = dist_points[1].classification_id;
    best_points[1].distance = dist_points[1].distance;
	
    best_points[2].classification_id = dist_points[2].classification_id;
    best_points[2].distance = dist_points[2].distance;
}
void get_3_NN(Point *new_point, Point *known_points, int num_points,
	BestPoint *best_points, int num_features) {

    #if TOPK_IMPL == 2
    /*
     * Streaming top-3 selection (no dist_points[]):
     * maintains best_points[0..2] sorted while scanning the knowledge base.
     */
    for (int i = 0; i < 3; i++) {
        best_points[i].distance = (DATA_TYPE) INFINITY;
        best_points[i].classification_id = (CLASS_ID_TYPE) 0;
    }
    int filled = 0;

    for (int i = 0; i < num_points; i++) {
        DATA_TYPE distance = (DATA_TYPE) 0.0;

        #if DIST_METHOD == 1 // Euclidean distance
        for (int j = 0; j < num_features; j++) {
            DATA_TYPE diff = (DATA_TYPE) new_point->features[j] - (DATA_TYPE) known_points[i].features[j];
            distance += diff * diff;
        }
        #if USE_SQRT == 1
            #if MATH_TYPE == 1 && DT == 2 // float
                distance = sqrtf(distance);
            #else // double
                distance = sqrt(distance);
            #endif
        #endif

        #elif DIST_METHOD == 2 // Manhattan distance
        for (int j = 0; j < num_features; j++) {
            #if MATH_TYPE == 1 && DT == 2 // float
            DATA_TYPE absdiff = fabsf((DATA_TYPE) new_point->features[j] - (DATA_TYPE) known_points[i].features[j]);
            #else // double
            DATA_TYPE absdiff = fabs((DATA_TYPE) new_point->features[j] - (DATA_TYPE) known_points[i].features[j]);
            #endif
            distance += absdiff;
        }
        #endif

        BestPoint cand;
        cand.classification_id = known_points[i].classification_id;
        cand.distance = distance;

        // Fast reject once full
        if (filled == 3 && cand.distance >= best_points[2].distance) {
            continue;
        }

        int pos = (filled < 3) ? filled : 2;
        while (pos > 0 && cand.distance < best_points[pos - 1].distance) { // strict '<' for tie behavior
            best_points[pos] = best_points[pos - 1];
            pos--;
        }
        best_points[pos] = cand;

        if (filled < 3) {
            filled++;
        }
    }

    #else
    #if DIMEM == 0
    BestPoint dist_points[num_points];
    #else
    BestPoint *dist_points = (BestPoint *) malloc(num_points*sizeof(BestPoint));
    #endif

    // calculate the distance between the Point to classify and each Point in the knowledge base
    for (int i = 0; i < num_points; i++) {
        DATA_TYPE distance = (DATA_TYPE) 0.0;

        #if DIST_METHOD == 1 // Euclidean distance
        for (int j = 0; j < num_features; j++) {
            DATA_TYPE diff = (DATA_TYPE) new_point->features[j] - (DATA_TYPE) known_points[i].features[j];
            distance += diff * diff;
        }
        #if USE_SQRT == 1
            #if MATH_TYPE == 1 && DT == 2 // float
                distance = sqrtf(distance);
            #else // double
                distance = sqrt(distance);
            #endif
        #endif

        #elif DIST_METHOD == 2 // Manhattan distance
        for (int j = 0; j < num_features; j++) {
            #if MATH_TYPE == 1 && DT == 2 // float
            DATA_TYPE absdiff = fabsf((DATA_TYPE) new_point->features[j] - (DATA_TYPE) known_points[i].features[j]);
            #else // double
            DATA_TYPE absdiff = fabs((DATA_TYPE) new_point->features[j] - (DATA_TYPE) known_points[i].features[j]);
            #endif
            distance += absdiff;
        }
        #endif

        dist_points[i].classification_id = known_points[i].classification_id;
        dist_points[i].distance = distance;
    }

    // select the 3 nearest Points: 3 first elements of dist_points
    select_3_nearest(dist_points, num_points);

    // copy the 3 first elements of dist_points to best_points
    copy_3_nearest(dist_points, best_points);

    #if DIMEM != 0
    free(dist_points);
    #endif
    #endif
}

/*
* Classify a given Point (instance) with a code version specialized for k=3.
* It returns the classified class ID.
*/
CLASS_ID_TYPE knn_classifyinstance_3(Point *new_point, Point *known_points, int num_points, int num_features) {

	//BestPoint *best_points = (BestPoint *) calloc(k, sizeof(BestPoint)) ;
    BestPoint best_points[3]; // Array with the k nearest points to the Point to classify

    // calculate the distances of the new point to each of the known points and get
    // the k nearest points
    get_3_NN(new_point, known_points, num_points, best_points, num_features);

	// use plurality voting of 3 classes to return the class inferred for the new point
	CLASS_ID_TYPE classID = plurality_voting_3(best_points);
	
	return classID;
}

#else
/**
*  Copy the top k nearest points (first k elements of dist_points)
*  to a data structure (best_points) with k points
*/
void copy_k_nearest(BestPoint *dist_points, BestPoint *best_points, K_TYPE k) {

    for(int i = 0; i < k; i++) {   // we only need the top k minimum distances
       best_points[i].classification_id = dist_points[i].classification_id;
       best_points[i].distance = dist_points[i].distance;
    }

}

/**
*  Get the k nearest points.
*  This version stores the k nearest points in the first k positions of dist_point
*/
void select_k_nearest(BestPoint *dist_points, int num_points, K_TYPE k) {

    #if TOPK_IMPL == 1
    /*
     * Insertion-based top-k selection:
     *  - keep dist_points[0..k-1] sorted (ascending by distance)
     *  - scan remaining points and insert into the top-k list when beneficial
     * Complexity: O(num_points * k) in the worst case; good for small k.
     */
    const int kk = (int)k;

    // Sort the first kk elements by insertion sort (small kk)
    for (int i = 1; i < kk; i++) {
        BestPoint key = dist_points[i];
        int j = i - 1;
        while (j >= 0 && key.distance < dist_points[j].distance) { // strict '<' for tie behavior
            dist_points[j + 1] = dist_points[j];
            j--;
        }
        dist_points[j + 1] = key;
    }

    // Process the remaining elements, maintaining a sorted top-k prefix
    for (int i = kk; i < num_points; i++) {
        BestPoint cand = dist_points[i];

        // Fast reject: not better than current worst in top-k
        if (cand.distance >= dist_points[kk - 1].distance) {
            continue;
        }

        // Insert cand into its position in dist_points[0..kk-1], shift right, drop worst
        int j = kk - 2;
        while (j >= 0 && cand.distance < dist_points[j].distance) {
            dist_points[j + 1] = dist_points[j];
            j--;
        }
        dist_points[j + 1] = cand;
    }

    #else
    // Baseline: partial selection sort to place the k smallest distances in dist_points[0..k-1]
    DATA_TYPE min_distance, distance_i;
    CLASS_ID_TYPE class_id_1;
    int index;

    for(int i = 0; i < k; i++) {  // we only need the top k minimum distances
        min_distance = dist_points[i].distance;
        index = i;
        for(int j = i+1; j < num_points; j++) {
            if(dist_points[j].distance < min_distance) {
                min_distance = dist_points[j].distance;
                index = j;
            }
        }
        if(index != i) { //swap
            distance_i = dist_points[index].distance;
            class_id_1 = dist_points[index].classification_id;

            dist_points[index].distance = dist_points[i].distance;
            dist_points[index].classification_id = dist_points[i].classification_id;

            dist_points[i].distance = distance_i;
            dist_points[i].classification_id = class_id_1;
        }
    }
    #endif
}


/*
* Main kNN function.
* It calculates the distances and calculates the nearest k points.
*/
void get_k_NN(Point *new_point, Point *known_points, int num_points,
	BestPoint *best_points, K_TYPE k,  int num_features) {

    #if TOPK_IMPL == 2
    /*
     * Streaming top-k selection (no dist_points[]):
     * directly maintains best_points[0..k-1] sorted while scanning the knowledge base.
     */
    const int kk = (int)k;

    // init
    for (int i = 0; i < kk; i++) {
        best_points[i].distance = (DATA_TYPE) INFINITY;
        best_points[i].classification_id = (CLASS_ID_TYPE) 0;
    }
    int filled = 0;

    for (int i = 0; i < num_points; i++) {
        DATA_TYPE distance = (DATA_TYPE) 0.0;

        #if DIST_METHOD == 1 // Euclidean distance
        for (int j = 0; j < num_features; j++) {
            DATA_TYPE diff = (DATA_TYPE) new_point->features[j] - (DATA_TYPE) known_points[i].features[j];
            distance += diff * diff;
        }
        #if USE_SQRT == 1
            #if MATH_TYPE == 1 && DT == 2 // float
                distance = sqrtf(distance);
            #else // double
                distance = sqrt(distance);
            #endif
        #endif

        #elif DIST_METHOD == 2 // Manhattan distance
        for (int j = 0; j < num_features; j++) {
            #if MATH_TYPE == 1 && DT == 2 // float
            DATA_TYPE absdiff = fabsf((DATA_TYPE) new_point->features[j] - (DATA_TYPE) known_points[i].features[j]);
            #else // double
            DATA_TYPE absdiff = fabs((DATA_TYPE) new_point->features[j] - (DATA_TYPE) known_points[i].features[j]);
            #endif
            distance += absdiff;
        }
        #endif

        BestPoint cand;
        cand.classification_id = known_points[i].classification_id;
        cand.distance = distance;

        // Fast reject once the buffer is full
        if (filled == kk && cand.distance >= best_points[kk - 1].distance) {
            continue;
        }

        // Insert cand into sorted best_points
        int pos = (filled < kk) ? filled : (kk - 1);
        while (pos > 0 && cand.distance < best_points[pos - 1].distance) { // strict '<' for tie behavior
            best_points[pos] = best_points[pos - 1];
            pos--;
        }
        best_points[pos] = cand;

        if (filled < kk) {
            filled++;
        }
    }

    #else
    // Baseline path: compute all distances into dist_points[], then select/copy the k best.
    #if DIMEM == 0
    BestPoint dist_points[num_points];
    #else
    BestPoint *dist_points = (BestPoint *) malloc(num_points*sizeof(BestPoint));
    #endif

    // calculate the distance between the Point to classify and each Point in the knowledge base
    for (int i = 0; i < num_points; i++) {
        DATA_TYPE distance = (DATA_TYPE) 0.0;

        #if DIST_METHOD == 1 // Euclidean distance
        for (int j = 0; j < num_features; j++) {
            DATA_TYPE diff = (DATA_TYPE) new_point->features[j] - (DATA_TYPE) known_points[i].features[j];
            distance += diff * diff;
        }
        #if USE_SQRT == 1
            #if MATH_TYPE == 1 && DT == 2 // float
                distance = sqrtf(distance);
            #else // double
                distance = sqrt(distance);
            #endif
        #endif

        #elif DIST_METHOD == 2 // Manhattan distance
        for (int j = 0; j < num_features; j++) {
            #if MATH_TYPE == 1 && DT == 2 // float
            DATA_TYPE absdiff = fabsf((DATA_TYPE) new_point->features[j] - (DATA_TYPE) known_points[i].features[j]);
            #else // double
            DATA_TYPE absdiff = fabs((DATA_TYPE) new_point->features[j] - (DATA_TYPE) known_points[i].features[j]);
            #endif
            distance += absdiff;
        }
        #endif

        dist_points[i].classification_id = known_points[i].classification_id;
        dist_points[i].distance = distance;
    }

    // select the k nearest Points: k first elements of dist_points
    select_k_nearest(dist_points, num_points, k);

    // copy the k first elements of dist_points to best_points
    copy_k_nearest(dist_points, best_points, k);

    #if DIMEM != 0
    free(dist_points);
    #endif
    #endif
}

/*
*	Classify using the k nearest neighbors identified by the get_k_NN
*	function. The classification uses plurality voting.
*
*	Note: it assumes that classes are identified from 0 to num_classes - 1.
*/
CLASS_ID_TYPE plurality_voting(K_TYPE k, BestPoint *best_points, int num_classes) {

	#if DIMEM == 0
	K_TYPE histogram[num_classes];  // maximum equals the value of k;
	//initialize the histogram
    for (int i = 0; i < num_classes; i++) {
        histogram[i] = 0;
    }
    #else
	K_TYPE *histogram = (K_TYPE *) calloc(NUM_CLASSES, sizeof(CLASS_ID_TYPE)) ;
	#endif

    // build the histogram
    for (int i = 0; i < k; i++) {
        BestPoint p = best_points[i];
        histogram[(int) p.classification_id] += 1;
    }
	
	CLASS_ID_TYPE classification_id = best_points[0].classification_id;
    K_TYPE max = 1; // maximum is k
    for (int i = 0; i < num_classes; i++) {

        if (histogram[i] > max) {
            max = histogram[i];
            classification_id = (CLASS_ID_TYPE) i;
        }
    }

	#if DIMEM != 0
	free(histogram);
	#endif
	
    return classification_id;
}

/*
* Classify a given Point (instance).
* It returns the classified class ID.
*/
CLASS_ID_TYPE knn_classifyinstance(Point *new_point, K_TYPE k, int num_classes, Point *known_points, int num_points, int num_features) {

	#if DIMEM != 0
	BestPoint *best_points = (BestPoint *) calloc(k, sizeof(BestPoint)) ;
    #else
	BestPoint best_points[k]; // Array with the k nearest points to the Point to classify
	#endif
	
    // calculate the distances of the new point to each of the known points and get
    // the k nearest points
    get_k_NN(new_point, known_points, num_points, best_points, k, num_features);

	// use plurality voting to return the class inferred for the new point
	CLASS_ID_TYPE classID = plurality_voting(k, best_points, num_classes);

	// content of the k best
	//for (int i = 0; i < k; i++) {
		//printf("ID = %d | distance = %e\n",best_points[i].classification_id, best_points[i].distance);
    //}
	#if DIMEM != 0
	free(best_points);
	#endif
	
	return classID;
}

#endif
