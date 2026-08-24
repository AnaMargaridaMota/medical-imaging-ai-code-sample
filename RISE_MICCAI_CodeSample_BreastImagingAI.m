function results = RISE_MICCAI_CodeSample_BreastImagingAI()
% RISE_MICCAI_CodeSample_BreastImagingAI
% -------------------------------------------------------------------------
% Representative research code sample for patient-wise breast imaging
% classification with image + age fusion.
%
% Demonstrates:
%   1) patient-wise stratified cross-validation
%   2) leakage-safe normalization of a clinical feature
%   3) transfer learning with a ResNet-50 image branch + age branch
%   4) image-level and patient-level evaluation
%   5) reproducible experiment configuration
%
% This is an anonymized and shortened version of a research pipeline used
% for preliminary breast tomosynthesis studies. Private datasets, patient
% identifiers, institutional paths, and trained weights are not included.
%
% Requirements:
%   MATLAB + Deep Learning Toolbox
%   ResNet-50 support package
%
% Expected local structure:
%   data/images/<class_name>/*.tif
%   data/clinical_features.xlsx  (columns: PatientID, Age)
%
% Patient ID convention in this sample:
%   filename = <PatientID>_<...>.<extension>
% -------------------------------------------------------------------------

clc; close all;
rng(42, "twister");

%% Configuration
cfg.imageSize      = [224 224 3];
cfg.numClasses     = 2;
cfg.numFolds       = 3;
cfg.miniBatchSize  = 64;
cfg.maxEpochs      = 100;       % reduced for a code sample
cfg.learningRate   = 1e-4;
cfg.l2Regularizer  = 1e-5;
cfg.optimizer      = "sgdm";

projectRoot = fileparts(mfilename("fullpath"));
cfg.dataDir       = fullfile(projectRoot, "data", "images");
cfg.clinicalFile  = fullfile(projectRoot, "data", "clinical_features.xlsx");
cfg.resultsDir    = fullfile(projectRoot, "results");

if ~exist(cfg.resultsDir, "dir")
    mkdir(cfg.resultsDir);
end

%% Load imaging data
imds = imageDatastore(cfg.dataDir, ...
    "IncludeSubfolders", true, ...
    "LabelSource", "foldernames");

if isempty(imds.Files)
    error("No images found in: %s", cfg.dataDir);
end

files = string(imds.Files);
labels = imds.Labels;
patientID = extractPatientID(files);

%% Load age and retain observations with available values
clinical = readtable(cfg.clinicalFile);
clinical.PatientID = string(clinical.PatientID);
clinical.Age = double(clinical.Age);

ageMap = containers.Map(clinical.PatientID, clinical.Age);
age = nan(numel(files),1);

for i = 1:numel(files)
    if isKey(ageMap, patientID(i))
        age(i) = ageMap(patientID(i));
    end
end

hasAge = ~isnan(age);
imds = subset(imds, find(hasAge));
patientID = patientID(hasAge);
age = age(hasAge);
labels = imds.Labels;

%% Construct patient-level labels and verify consistency
[patients, ~, imageToPatient] = unique(patientID);
patientLabel = categorical(strings(numel(patients),1));

for p = 1:numel(patients)
    currentLabels = unique(labels(imageToPatient == p));
    if numel(currentLabels) ~= 1
        error("Patient %s has inconsistent labels.", patients(p));
    end
    patientLabel(p) = currentLabels(1);
end

classNames = categories(labels);
if numel(classNames) ~= cfg.numClasses
    error("Expected %d classes, found %d.", cfg.numClasses, numel(classNames));
end

%% Patient-wise stratified cross-validation
cv = cvpartition(patientLabel, "KFold", cfg.numFolds);

foldMetricsImage = table();
foldMetricsPatient = table();
foldPredictions = cell(cfg.numFolds,1);

for fold = 1:cfg.numFolds
    fprintf("\nFold %d/%d\n", fold, cfg.numFolds);

    trainPatients = patients(training(cv, fold));
    testPatients  = patients(test(cv, fold));

    trainMask = ismember(patientID, trainPatients);
    testMask  = ismember(patientID, testPatients);

    % Explicit leakage check
    overlap = intersect(patientID(trainMask), patientID(testMask));
    assert(isempty(overlap), "Patient leakage detected.");

    imdsTrain = subset(imds, trainMask);
    imdsTest  = subset(imds, testMask);

    ageTrain = age(trainMask);
    ageTest  = age(testMask);

    % Normalize using training data only
    ageMu = mean(ageTrain);
    ageSigma = std(ageTrain);
    if ageSigma == 0
        ageSigma = 1;
    end
    ageTrain = single((ageTrain - ageMu) / ageSigma);
    ageTest  = single((ageTest  - ageMu) / ageSigma);

    fprintf("Training patients: %d | Test patients: %d\n", ...
        numel(trainPatients), numel(testPatients));

    %% Datastores
    augmenter = imageDataAugmenter( ...
        "RandXReflection", true, ...
        "RandRotation", [-15 15], ...
        "RandXShear", [-8 8]);

    dsTrain = makeMultimodalDatastore( ...
        imdsTrain, ageTrain, cfg.imageSize, true, augmenter);

    dsTest = makeMultimodalDatastore( ...
        imdsTest, ageTest, cfg.imageSize, false, []);

    %% Model
    net = buildAgeFusionResNet50(cfg.numClasses);

    options = trainingOptions(cfg.optimizer, ...
        "MiniBatchSize", cfg.miniBatchSize, ...
        "MaxEpochs", cfg.maxEpochs, ...
        "InitialLearnRate", cfg.learningRate, ...
        "L2Regularization", cfg.l2Regularizer, ...
        "Shuffle", "every-epoch", ...
        "Verbose", false, ...
        "ExecutionEnvironment", "auto");

    trainedNet = trainnet(dsTrain, net, "crossentropy", options);

    %% Image-level predictions
    scores = minibatchpredict(trainedNet, dsTest);
    scores = gather(extractdataIfNeeded(scores));

    if size(scores,1) == cfg.numClasses
        scores = scores.';
    end

    [~, predictedIndex] = max(scores, [], 2);
    yTrueImage = imdsTest.Labels;
    yPredImage = categorical(classNames(predictedIndex), classNames);

    foldMetricsImage = [foldMetricsImage; ...
        classificationMetrics(yTrueImage, yPredImage, fold, "Image")];

    %% Patient-level prediction by mean score aggregation
    patientTest = patientID(testMask);
    [testPatientsUnique, ~, imageToTestPatient] = unique(patientTest);

    [scoresPatient, yTruePatient] = aggregateByPatient( ...
        scores, yTrueImage, imageToTestPatient, testPatientsUnique);

    [~, predictedPatientIndex] = max(scoresPatient, [], 2);
    yPredPatient = categorical( ...
        classNames(predictedPatientIndex), classNames);

    foldMetricsPatient = [foldMetricsPatient; ...
        classificationMetrics(yTruePatient, yPredPatient, fold, "Patient")];

    foldPredictions{fold} = table( ...
        testPatientsUnique, string(yTruePatient), string(yPredPatient), ...
        scoresPatient(:,1), scoresPatient(:,2), ...
        "VariableNames", ...
        ["PatientID","TrueClass","PredictedClass","ScoreClass1","ScoreClass2"]);
end

%% Save compact results
results.imageMetrics = foldMetricsImage;
results.patientMetrics = foldMetricsPatient;
results.patientPredictions = vertcat(foldPredictions{:});
results.configuration = cfg;

save(fullfile(cfg.resultsDir, "code_sample_results.mat"), "results");

disp("Completed patient-wise cross-validation.");
disp(results.patientMetrics);

end


%% ------------------------------------------------------------------------
function patientID = extractPatientID(files)
% Extract the identifier before the first underscore in each filename.

patientID = strings(numel(files),1);

for i = 1:numel(files)
    [~, name, ~] = fileparts(files(i));
    tokens = split(name, "_");
    patientID(i) = tokens(1);
end
end


%% ------------------------------------------------------------------------
function ds = makeMultimodalDatastore(imds, age, imageSize, doAugment, augmenter)
% Return observations as: {image, age, label}.

dsImage = fileDatastore(imds.Files, ...
    "ReadFcn", @imread, ...
    "FileExtensions", {".png",".jpg",".jpeg",".tif",".tiff",".bmp"});

dsAge = arrayDatastore(single(age(:)), "IterationDimension", 1);
dsLabel = arrayDatastore(imds.Labels, "IterationDimension", 1);

ds = combine(dsImage, dsAge, dsLabel);
ds = transform(ds, @(x) prepareObservation( ...
    x, imageSize, doAugment, augmenter));
end


%% ------------------------------------------------------------------------
function out = prepareObservation(data, imageSize, doAugment, augmenter)
% Prepare one image + age + target observation.

I = data{1};
age = data{2};
Y = data{3};

if ndims(I) == 2 || size(I,3) == 1
    I = repmat(I, 1, 1, 3);
end

I = imresize(single(I), imageSize(1:2));

if doAugment
    I = augment(augmenter, I);
end

out = {I, single(age), Y};
end


%% ------------------------------------------------------------------------
function net = buildAgeFusionResNet50(numClasses)
% ResNet-50 image branch fused with a one-dimensional age branch.
% The standard ImageNet classification head is replaced by:
%   image features + age embedding -> fusion -> classification.

base = resnet50;
graph = layerGraph(base);

% Remove the original ImageNet classification head.
graph = removeLayers(graph, ...
    ["fc1000","fc1000_softmax","ClassificationLayer_fc1000"]);

imageHead = flattenLayer("Name", "image_features");

ageBranch = [
    featureInputLayer(1, "Name", "age_input", "Normalization", "none")
    fullyConnectedLayer(8, "Name", "age_fc")
    reluLayer("Name", "age_relu")
    dropoutLayer(0.2, "Name", "age_dropout")
];

fusionHead = [
    concatenationLayer(1, 2, "Name", "fusion")
    dropoutLayer(0.4, "Name", "fusion_dropout")
    fullyConnectedLayer(numClasses, "Name", "classifier")
    softmaxLayer("Name", "softmax")
];

graph = addLayers(graph, imageHead);
graph = addLayers(graph, ageBranch);
graph = addLayers(graph, fusionHead);

graph = connectLayers(graph, "avg_pool", "image_features");
graph = connectLayers(graph, "image_features", "fusion/in1");
graph = connectLayers(graph, "age_dropout", "fusion/in2");

net = dlnetwork(graph);
end


%% ------------------------------------------------------------------------
function [scoresPatient, yTruePatient] = aggregateByPatient( ...
    scoresImage, yTrueImage, imageToPatient, patients)

nPatients = numel(patients);
nClasses = size(scoresImage,2);

scoresPatient = zeros(nPatients, nClasses);
yTruePatient = categorical(strings(nPatients,1));

for p = 1:nPatients
    idx = imageToPatient == p;

    scoresPatient(p,:) = mean(scoresImage(idx,:), 1);

    labels = unique(yTrueImage(idx));
    if numel(labels) ~= 1
        error("Patient %s has inconsistent test labels.", patients(p));
    end
    yTruePatient(p) = labels(1);
end
end


%% ------------------------------------------------------------------------
function T = classificationMetrics(yTrue, yPred, fold, level)
% Compact fold-level metrics. For binary tasks, class 2 is treated as
% positive only for sensitivity/specificity/F1 reporting.

classNames = categories(yTrue);
positiveClass = categorical(classNames(2), classNames);

TP = sum(yTrue == positiveClass & yPred == positiveClass);
TN = sum(yTrue ~= positiveClass & yPred ~= positiveClass);
FP = sum(yTrue ~= positiveClass & yPred == positiveClass);
FN = sum(yTrue == positiveClass & yPred ~= positiveClass);

accuracy = mean(yTrue == yPred);
precision = TP / max(TP + FP, eps);
sensitivity = TP / max(TP + FN, eps);
specificity = TN / max(TN + FP, eps);
f1 = 2 * precision * sensitivity / max(precision + sensitivity, eps);

T = table(fold, string(level), accuracy, sensitivity, specificity, f1, ...
    "VariableNames", ...
    ["Fold","Level","Accuracy","Sensitivity","Specificity","F1"]);
end


%% ------------------------------------------------------------------------
function x = extractdataIfNeeded(x)
if isa(x, "dlarray")
    x = extractdata(x);
end
end
