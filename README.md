# Physics-Informed Digital Twin Prototype for Apple Cold Storage

A Python-based, data-driven and physics-informed modelling project for
analysing thermal behaviour and condensation potential in commercial
apple cold storage. The workflow combines historical multi-sensor
measurements, dew-point calculations, sensor-quality assessment, spatial
reconstruction, Grey-Box thermal modelling, machine-learning
forecasting, Physics-Informed Neural Networks (PINNs), interactive 3D
visualisation and illustrative what-if simulations.

> **Project status:** Offline / historical-data-driven Digital Twin
> prototype. The current implementation is not connected to live sensors
> and does not control refrigeration equipment.

------------------------------------------------------------------------

## Table of Contents

-   [1. Project Overview](#1-project-overview)
-   [2. Research Background](#2-research-background)
-   [3. Dataset](#3-dataset)
-   [4. Project Objectives](#4-project-objectives)
-   [5. Complete Workflow](#5-complete-workflow)
-   [6. Physical Principles](#6-physical-principles)
-   [7. Forecasting and Modelling](#7-forecasting-and-modelling)
-   [8. Spatial Reconstruction and 3D
    Visualisation](#8-spatial-reconstruction-and-3d-visualisation)
-   [9. What-if Scenario Simulation](#9-what-if-scenario-simulation)
-   [10. Results](#10-results)
-   [11. Is This a Digital Twin?](#11-is-this-a-digital-twin)
-   [12. Repository Structure](#12-repository-structure)
-   [13. Installation and Execution](#13-installation-and-execution)
-   [14. Generated Outputs](#14-generated-outputs)
-   [15. Limitations](#15-limitations)
-   [16. Future Improvements](#16-future-improvements)
-   [17. Technologies Used](#17-technologies-used)
-   [18. References and Dataset
    Citation](#18-references-and-dataset-citation)

------------------------------------------------------------------------

## 1. Project Overview

Apple quality during cold storage depends strongly on temperature and
humidity. High humidity helps reduce moisture loss and preserve fruit
weight, but it can also create conditions for water condensation on
apple surfaces. Surface condensation can promote microbial growth and
postharvest decay.

This project uses historical measurements from a commercial apple
cold-storage facility to develop an offline virtual representation of
the storage environment. It analyses the relationship between air
temperature, apple-surface temperature and relative humidity, estimates
dew point and dew-point undershoot (DPU), reconstructs sensor locations
in three dimensions, and forecasts future air and surface temperatures.

The modelling workflow combines:

1.  Data engineering and sensor-quality control.
2.  Psychrometric calculations and condensation-potential assessment.
3.  Grey-Box physical thermal modelling.
4.  Conventional machine-learning baselines.
5.  Physics-Informed Neural Networks (PINNs).
6.  A Hybrid Grey-Box--PINN model.
7.  Interactive three-dimensional sensor visualisation.
8.  Illustrative cooling-setpoint and cooling-state scenarios.

The main goal is to demonstrate how historical sensor data and physical
models can support improved monitoring and analysis of apple
cold-storage conditions.

## 2. Research Background

The project is based on the scientific principle that condensation can
form when the temperature of an apple surface falls below the dew-point
temperature of the surrounding air.

The related research article identifies several mechanisms that can
trigger dew-point undershoot in commercial apple storage, including:

-   Door openings and the entry of warm, humid air.
-   Loading of warm, non-precooled fruit.
-   Defrost cycles and moisture released around the cooling unit.
-   Ventilation-driven mixing of air with different temperature and
    humidity conditions.
-   Local temperature differences between bins and storage positions.

These mechanisms demonstrate why condensation risk can vary across
locations within the same cold room.

The project uses the measured variables and operational metadata to
study the thermal behaviour of the cold room. It does not claim to
reproduce or classify every physical condensation mechanism
individually.

## 3. Dataset

### 3.1 Source

The project uses the publicly available dataset:

**Time-series dataset of air temperature, fruit surface temperature and
humidity in commercial apple cold storage**

-   Repository: Mendeley Data
-   Dataset DOI:
    [10.17632/h4sghvyjyt.2](https://doi.org/10.17632/h4sghvyjyt.2)
-   Dataset page: https://data.mendeley.com/datasets/h4sghvyjyt/2

The dataset contains historical measurements from commercial apple
cold-storage experiments. The notebook processes campaigns T2, T3, T4
and T5.

### 3.2 Main measured variables

  Variable        Description                                     Unit
  --------------- ----------------------------------------------- ---------------
  `T_Air`         Air temperature near the sensor                 °C
  `T_Surf`        Apple-surface temperature                       °C
  `H_Air`         Relative humidity of the surrounding air        \% RH
  `CO2`           Carbon dioxide concentration, where available   \%
  `O2`            Oxygen concentration, where available           \%
  `Speed`         Air-speed measurements in T3, where available   m/s
  `seconds1970`   Unix timestamp                                  seconds
  `DateTime`      Recorded date and time                          source format

The original sensor setup used Sensirion STS35 sensors for fruit-surface
temperature and Sensirion SHT45 sensors for air temperature and relative
humidity. Sensor-position lists and event logs provide additional
information about the cold-room layout and operating conditions.

### 3.3 Campaign coverage

The notebook reports the following raw thermal observation counts during
extraction:

  Campaign      Raw thermal observations   Five-minute room-level records
  ----------- -------------------------- --------------------------------
  T2                             338,204                            5,707
  T3                             186,251                            1,708
  T4                              68,986                            1,137
  T5                             600,657                           10,697
  **Total**                **1,194,098**                       **19,249**

The five-minute records are the regularised room-level time series used
by the later forecasting workflow. The raw observation counts refer to
the extracted thermal sensor records and should not be confused with the
number of independent fruit samples.

### 3.4 Additional source files

The data archive also contains:

-   Sensor-position registers.
-   Experimental-condition tables.
-   Event logs documenting changes in setpoints, ventilation and
    defrosting.
-   Cold-room and bin geometry.
-   Calibration-offset documentation.
-   Gas measurements.
-   Air-speed measurements for T3.

The notebook extracts and organises these source materials. The current
forecasting models primarily use thermal measurements and selected
operating-condition features. Gas and air-speed records are not
currently incorporated as dynamic state variables in the Grey-Box
thermal equations.

### 3.5 Data-quality considerations

The source dataset contains communication gaps, varying sampling
intervals and relative-humidity readings above 100%. The original
dataset documentation explains that readings above 100% RH can indicate
saturation of the humidity sensor membrane under high-humidity or
condensation conditions.

The notebook flags out-of-range humidity observations and excludes
invalid humidity values from dew-point calculations rather than silently
treating them as valid measurements.

------------------------------------------------------------------------

## 4. Project Objectives

The project has the following objectives:

1.  Process and harmonise multi-sensor measurements from four apple
    cold-storage campaigns.
2.  Investigate timestamp consistency, missing data, duplicate records
    and sensor quality.
3.  Calculate air dew-point temperature from air temperature and
    relative humidity.
4.  Estimate dew-point undershoot and identify potential condensation
    conditions.
5.  Reconstruct the three-dimensional positions of sensors inside the
    cold room.
6.  Build a two-state physical model for air and apple-surface
    temperature.
7.  Compare physical, conventional machine-learning and physics-informed
    forecasting methods.
8.  Forecast air and apple-surface temperature 30 minutes ahead.
9.  Visualise historical sensor measurements in an interactive 3D
    cold-room representation.
10. Explore illustrative changes in cooling setpoint and cooling-system
    state.

------------------------------------------------------------------------

## 5. Complete Workflow

### Step 1 --- Dataset acquisition and extraction

The notebook reads the campaign-specific thermal sensor files and
associated metadata for T2, T3, T4 and T5.

It organises the data into campaign-level tables and preserves sensor
identifiers and source-file information.

### Step 2 --- Sensor harmonisation and metadata extraction

Sensor identifiers are standardised so that measurements can be linked
to the correct sensor register. Numeric measurements are converted to
appropriate data types.

The workflow also reads experimental conditions, event logs, sensor
positions, calibration documentation and cold-room geometry.

### Step 3 --- Timestamp investigation

The notebook compares the human-readable timestamps with Unix
timestamps. It investigates time-zone differences and the
daylight-saving transition in Germany.

Unix timestamps are converted to UTC and used as the common time
reference for subsequent analysis.

### Step 4 --- Data-quality assessment

The notebook:

-   Investigates missing measurements and long communication gaps.
-   Identifies exact duplicate records.
-   Removes exact duplicate observations from the modelling base.
-   Checks sensor sampling intervals.
-   Flags invalid relative-humidity measurements.
-   Evaluates the completeness of air and surface temperature
    measurements.
-   Compares alternative sensor-selection strategies.

A T2 sensitivity analysis compares a strict paired-sensor selection with
a broader thermal-sensor selection. The broader approach increases valid
thermal observation coverage in the analysed common period by
approximately 52.56%. The primary modelling workflow nevertheless
retains its stricter paired-completeness sensor-selection rule.

### Step 5 --- Dew-point and DPU calculation

The Magnus approximation is used to calculate air dew-point temperature
from air temperature and relative humidity.

The notebook defines:

\[ DPU = T\_{`\mathrm{Surf}`{=tex}} - T\_{`\mathrm{dew}`{=tex}} \]

Under this sign convention:

-   `DPU < 0`: the apple surface is below the air dew point; a potential
    condensation condition exists.
-   `DPU = 0`: the apple surface is at the dew point.
-   `DPU > 0`: the apple surface is above the dew point; the DPU
    condition is not present.

The notebook also calculates:

\[ `\Delta `{=tex}T = T\_{`\mathrm{Air}`{=tex}} -
T\_{`\mathrm{Surf}`{=tex}} \]

DPU is an indirect condensation-potential indicator. It is not a direct
measurement of liquid water on the fruit.

### Step 6 --- Event alignment and thermal feature engineering

Operational events are aligned with the sensor time series using the
last known event information.

The notebook derives operating features such as setpoint, fan duty and
an inferred binary cooling state. It also calculates historical lag
features for air temperature, surface temperature, relative humidity,
dew point and DPU.

The inferred cooling state is based on event descriptions and should be
treated as an approximation rather than a direct compressor-state
measurement.

### Step 7 --- Five-minute temporal regularisation

Sensor data are aggregated into five-minute intervals using median
values. A complete five-minute time grid is then constructed for each
campaign.

Operational events are aligned to this grid. Missing measurement values
are retained as missing values rather than automatically filled with
fabricated sensor measurements.

The notebook validates the regularity of the resulting time grid and
checks the alignment of historical lag features.

### Step 8 --- Spatial sensor reconstruction

The notebook uses the cold-room geometry and sensor registers to
calculate sensor coordinates.

The spatial reconstruction uses:

-   Stack number.
-   Tier number.
-   Row position.
-   Within-bin sensor position.
-   Bin dimensions.
-   Room dimensions and gaps.

The resulting coordinates are expressed as:

-   `x_m`: stack-axis position.
-   `y_m`: row-axis position.
-   `z_m`: vertical position.

The notebook identifies mapped sensors and separately reports non-bin
and unmapped positions. The T2 geometry is explicitly marked as
provisional in the spatial metadata and should be verified before
treating its coordinates as final.

### Step 9 --- Exploratory data analysis

The notebook generates campaign-level descriptive statistics and
time-series visualisations of:

-   Air temperature.
-   Apple-surface temperature.
-   Dew-point temperature.
-   DPU.
-   Relative humidity.
-   Spatial variation in DPU.

These analyses help identify differences in thermal behaviour across
campaigns and sensor locations.

------------------------------------------------------------------------

## 6. Physical Principles

### 6.1 Dew-point temperature

Dew point is calculated from air temperature and relative humidity using
the Magnus approximation:

\[ `\gamma `{=tex}=
`\ln`{=tex}`\left`{=tex}(`\frac{RH}{100}`{=tex}`\right`{=tex}) +
`\frac{17.625T_{\mathrm{Air}}}`{=tex} {243.04+T\_{`\mathrm{Air}`{=tex}}}
\]

\[ T\_{`\mathrm{dew}`{=tex}} =
`\frac{243.04\gamma}{17.625-\gamma}`{=tex} \]

where:

-   (T\_{`\mathrm{Air}`{=tex}}) is air temperature in °C.
-   (RH) is relative humidity in percent.
-   (T\_{`\mathrm{dew}`{=tex}}) is dew-point temperature in °C.

### 6.2 Dew-point undershoot

The notebook uses:

\[ DPU=T\_{`\mathrm{Surf}`{=tex}}-T\_{`\mathrm{dew}`{=tex}} \]

A negative DPU indicates that the fruit surface is colder than the
surrounding air dew point. This condition indicates potential
condensation, although actual wetness is not directly measured by the
dataset.

### 6.3 Two-state Grey-Box thermal model

The physical model describes two temperature states:

-   (T_a): air temperature.
-   (T_s): apple-surface temperature.

The governing equations are:

\[ `\frac{dT_a}{dt}`{=tex} = -k_cu(T_a-T\_{`\mathrm{set}`{=tex}})
+k\_{as}(T_s-T_a) \]

\[ `\frac{dT_s}{dt}`{=tex} = k_s(T_a-T_s) \]

where:

-   (k_c): effective cooling-response parameter.
-   (k\_{as}): air-to-surface thermal coupling parameter.
-   (k_s): surface thermal-response parameter.
-   (u): binary cooling-system state.
-   (T\_{`\mathrm{set}`{=tex}}): operating setpoint.

The model is discretised using a matrix-exponential method for
constant-control intervals. Parameters are estimated separately for each
experimental campaign using training-period transitions.

------------------------------------------------------------------------

## 7. Forecasting and Modelling

### 7.1 Forecasting target

The main forecasting task is to predict:

-   Air temperature 30 minutes ahead.
-   Apple-surface temperature 30 minutes ahead.

The five-minute grid means that a 30-minute forecast corresponds to six
time steps.

### 7.2 Input features

The conventional machine-learning workflow considers available features
such as:

-   Current air temperature.
-   Current apple-surface temperature.
-   Relative humidity.
-   Dew-point temperature.
-   DPU.
-   Air-to-surface temperature difference.
-   Setpoint.
-   Cooling-system state.
-   Fan duty.
-   Historical temperature, humidity and DPU values.

### 7.3 Chronological data splitting

The notebook uses chronological splitting to avoid randomly mixing
future observations into the training set:

  Split          Proportion
  ------------ ------------
  Training              70%
  Validation            15%
  Testing               15%

Forecasting pairs are checked to ensure that the intended 30-minute
horizon is maintained and that training and validation targets do not
cross their chronological boundaries.

### 7.4 Models implemented

  -----------------------------------------------------------------------
  Model                               Purpose
  ----------------------------------- -----------------------------------
  Persistence                         Baseline using the current
                                      temperature as the future
                                      prediction

  Grey-Box                            Physical prediction based on
                                      thermal dynamics

  Ridge Regression                    Regularised linear machine-learning
                                      baseline

  Random Forest                       Nonlinear ensemble regression

  HistGradientBoosting                Gradient-boosted tree regression

  PINN                                Neural forecasting model with a
                                      physics-informed loss

  Hybrid Grey-Box--PINN               Grey-Box forecast corrected by a
                                      learned residual model
  -----------------------------------------------------------------------

### 7.5 Physics-Informed Neural Network

The PINN uses a neural network to estimate future thermal states while
incorporating the physical thermal equations into its training
objective.

Its loss includes:

-   Data-fitting loss.
-   Physical-equation residual loss.
-   Regularisation of learned physical parameters towards the Grey-Box
    estimates.

### 7.6 Hybrid Grey-Box--PINN

The hybrid model starts with the Grey-Box thermal prediction and adds a
bounded neural-network correction.

This approach combines a physical baseline with a learned correction
intended to account for behaviour that the simplified physical equations
do not fully capture.

### 7.7 Model evaluation

The notebook evaluates the models using:

-   Mean Absolute Error (MAE).
-   Root Mean Squared Error (RMSE).
-   Prediction bias.
-   Coefficient of determination ((R\^2)).

The best model is selected separately for each campaign and temperature
target using validation MAE. The selected model is then evaluated on the
chronological test data.

The notebook also estimates exploratory prediction intervals from
validation residuals. These intervals are not presented as having formal
split-conformal coverage guarantees.

------------------------------------------------------------------------

## 8. Spatial Reconstruction and 3D Visualisation

The project generates spatial representations of the cold room using
Plotly and reconstructed sensor coordinates.

The spatial analysis includes:

1.  Two-dimensional top-view DPU maps.
2.  Two-dimensional elevation views.
3.  Interactive three-dimensional sensor-position maps.
4.  Campaign-specific interactive 3D cold-room dashboards.
5.  Historical sensor visualisation across selected timestamps.

The campaign dashboards are exported as standalone HTML files. Their
animated sensor views use historical measurements sampled from the
campaign time series. They are not connected to live sensor streams.

The separate spatial DPU maps provide information about the mean DPU at
mapped sensor positions.

------------------------------------------------------------------------

## 9. What-if Scenario Simulation

The notebook performs four illustrative scenarios for each campaign,
giving 16 campaign-scenario combinations in total.

  Scenario          Description
  ----------------- ------------------------------------
  Baseline          Current setpoint and cooling state
  Lower setpoint    Setpoint reduced by 0.5 °C
  Higher setpoint   Setpoint increased by 0.5 °C
  Cooling off       Cooling state assumed to be off

Each scenario is simulated for six hours using the fitted Grey-Box
thermal model and a five-minute time step.

The outputs show simulated air and apple-surface temperatures.

**Important:** These are illustrative simulations, not experimentally
validated refrigeration-control strategies. The current Grey-Box model
does not include a calibrated airflow-to-heat-transfer term, so the
notebook does not simulate a dedicated fan or ventilation-control
scenario.

The scenario simulation also does not predict future relative humidity
or future DPU. Therefore, it should not be interpreted as a validated
six-hour condensation-risk forecast.

------------------------------------------------------------------------

## 10. Results

### 10.1 Selected models

The notebook selects a model for each campaign and target based on
validation MAE.

  Campaign   Target                Validation-selected model
  ---------- --------------------- ---------------------------
  T2         Air temperature       Persistence
  T2         Surface temperature   Grey-Box
  T3         Air temperature       Random Forest
  T3         Surface temperature   Persistence
  T4         Air temperature       PINN
  T4         Surface temperature   HistGradientBoosting
  T5         Air temperature       HistGradientBoosting
  T5         Surface temperature   Ridge Regression

### 10.2 Selected-model test performance

The following results are from the notebook's held-out chronological
test data. Errors are in °C.

  -------------------------------------------------------------------------------------------
  Campaign   Target    Selected model                Test         MAE        RMSE          R²
                                                  samples                         
  ---------- --------- ---------------------- ----------- ----------- ----------- -----------
  T2         Air       Persistence                    851      0.0488      0.3394      0.5733

  T2         Surface   Grey-Box                       851      0.0581      0.2835      0.6831

  T3         Air       Random Forest                  251      0.1383      0.1609     -1.0858

  T3         Surface   Persistence                    251      0.0176      0.0230      0.9489

  T4         Air       PINN                           165      0.0531      0.0884     -0.2064

  T4         Surface   HistGradientBoosting           165      0.0385      0.0505     -0.7806

  T5         Air       HistGradientBoosting         1,599      0.0773      0.1125     -0.1984

  T5         Surface   Ridge                        1,599      0.0259      0.0316      0.0414
  -------------------------------------------------------------------------------------------

### 10.3 Interpretation

The results show that no single forecasting method is best across every
campaign and target.

The Persistence baseline performs particularly well for T3
surface-temperature forecasting. Grey-Box performs well for T2 surface
temperature. PINN is selected for T4 air temperature, while conventional
models are selected for several T5 and other campaign targets.

However, several test (R\^2) values are negative. This indicates that
some selected models do not generalise well to the corresponding
held-out test period relative to a mean-based prediction benchmark.

The results should therefore be presented as an initial comparative
modelling study rather than evidence that every model provides reliable
forecasts in all storage conditions.

### 10.4 Grey-Box parameter identifiability

The Grey-Box optimiser successfully returned fitted parameters for all
four campaigns. However, the notebook reports weak-identifiability
warnings for T2 and T3 because the estimated air-surface coupling
parameter reached its lower bound.

The T4 and T5 parameter fits do not report the same identifiability
warning.

This difference should be considered when interpreting the physical
meaning and reliability of the estimated parameters.

### 10.5 Prediction intervals

The notebook produces exploratory validation-residual-based prediction
intervals. Their empirical test coverage varies between campaigns and
targets.

Because the validation data are also used for model selection and
neural-network early stopping, the implementation does not claim formal
split-conformal coverage guarantees.

------------------------------------------------------------------------

## 11. Is This a Digital Twin?

The project can accurately be described as an **offline, data-driven
Digital Twin prototype**.

It includes several important Digital Twin components:

-   A real physical reference system: the commercial apple cold-storage
    facility.
-   Historical sensor measurements from that facility.
-   A reconstructed virtual representation of the cold room.
-   Sensor positions mapped to the virtual environment.
-   Physical thermal modelling.
-   Machine-learning and physics-informed forecasting.
-   Interactive visualisation of historical sensor behaviour.
-   What-if simulation of alternative thermal operating conditions.

These features go beyond a simple static visualisation or ordinary
data-analysis notebook.

However, the current implementation is not a fully operational,
real-time Digital Twin because it does not yet include:

-   Live data ingestion from the original IoT sensor infrastructure.
-   Automatic synchronisation between the physical and virtual systems.
-   A live operational dashboard.
-   Direct communication with the refrigeration controller.
-   Closed-loop feedback or automatic control actions.

A suitable description for the current project is:

**Offline Physics-Informed Digital Twin Prototype for Apple Cold Storage
Thermal Monitoring and Predictive Analysis.**

This description reflects the implemented work without claiming
real-time capabilities that have not yet been developed.

------------------------------------------------------------------------

## 12. Repository Structure

A recommended GitHub repository structure is:

``` text
apple-cold-storage-digital-twin/
│
├── Apple_cold_storage_digital_twin.ipynb
│
├── README.md
│
├── requirements.txt
│
├── data/
│   └── README.md
│
├── outputs/
│   ├── figures/
│   ├── tables/
│   ├── dashboards/
│   ├── models/
│   └── scenarios/
│
└── references/
    └── research_papers.md
```

The notebook currently writes its generated results to:

``` text
/content/APPLE_DIGITAL_TWIN/final/
```

The suggested repository layout is a recommended organisation for
publishing the project; the current notebook does not automatically
create every directory in that GitHub structure.

The original dataset should preferably be downloaded from Mendeley Data
rather than duplicated unnecessarily in the repository.

------------------------------------------------------------------------

## 13. Installation and Execution

### 13.1 Recommended environment

The notebook is designed around a Google Colab-style environment and
uses `/content` paths.

Recommended software:

-   Python 3.10 or later.
-   Jupyter Notebook or Google Colab.
-   CPU or CUDA-enabled GPU for PyTorch training.

### 13.2 Install dependencies

``` bash
pip install pandas numpy matplotlib seaborn plotly
pip install python-docx scipy scikit-learn joblib
pip install torch
```

For GPU-enabled PyTorch, install the build appropriate for the available
CUDA environment.

### 13.3 Download the dataset

Download the original dataset from:

https://data.mendeley.com/datasets/h4sghvyjyt/2

Upload the outer archive to the Colab `/content` directory.

The notebook's dataset-extraction commands in the acquisition cell are
currently commented out. Enable and run the following commands before
executing the extraction code:

``` python
!unzip -q "/content/Air, surface and dew point temperature under high.zip" \
    -d /content/air_surface_dew_point

!unzip -q "/content/air_surface_dew_point/Air, surface and dew point temperature under high/TTH_ColdRoom_June19.zip" \
    -d /content/TTH_ColdRoom_June19
```

The extracted files should then be available under:

``` text
/content/TTH_ColdRoom_June19/TTH_ColdRoom/
```

### 13.4 Run the notebook

1.  Open `Apple_cold_storage_digital_twin.ipynb` in Google Colab.
2.  Upload the notebook and the dataset archive.
3.  Enable and run the two extraction commands.
4.  Execute the notebook from the first cell to the last cell.
5.  Allow the data preparation, model training, evaluation and dashboard
    generation sections to complete.
6.  Download the generated output directory before the Colab runtime is
    disconnected.

The notebook automatically selects CUDA when available; otherwise, it
uses the CPU.

------------------------------------------------------------------------

## 14. Generated Outputs

After a successful run, the workflow creates an output directory
containing tables, figures, trained models, dashboards and scenario
results.

Examples of generated artefacts include:

### Tables

-   Sensor-quality reports.
-   Campaign-level descriptive statistics.
-   Five-minute regularised datasets.
-   Spatial sensor-coordinate tables.
-   Grey-Box parameter and identifiability reports.
-   Model-training registers.
-   Validation and test predictions.
-   Validation and test model metrics.
-   Selected-model performance results.
-   Prediction-interval results.
-   T2 sensor-coverage and sensitivity-analysis tables.
-   What-if scenario results.

### Figures

-   Campaign thermal time series.
-   Dew-point undershoot plots.
-   Spatial DPU top-view maps.
-   Spatial DPU elevation maps.
-   Selected-model forecast comparisons.
-   What-if scenario plots.

### Trained models

-   Conventional machine-learning model files (`.joblib`).
-   PINN state dictionaries (`.pt`).
-   Hybrid model state dictionaries (`.pt`).
-   Training-history tables.

### Interactive dashboards

The notebook generates four campaign-specific interactive HTML
dashboards:

``` text
T2_3D_Digital_Twin.html
T3_3D_Digital_Twin.html
T4_3D_Digital_Twin.html
T5_3D_Digital_Twin.html
```

It also creates campaign-specific what-if scenario dashboards.

------------------------------------------------------------------------

## 15. Limitations

The following limitations should be considered when interpreting the
results.

1.  **Historical rather than live data:** The current workflow processes
    recorded files and does not receive continuous measurements from the
    physical cold room.

2.  **Indirect condensation assessment:** DPU indicates a thermodynamic
    condition that can lead to condensation. The project does not
    directly measure liquid-water accumulation using wetness sensors.

3.  **Humidity limitations:** Humidity sensors can drift under prolonged
    high-humidity conditions. Values above 100% RH require careful
    interpretation and are excluded from the valid dew-point
    calculation.

4.  **Room-level aggregation:** Median aggregation across sensors can
    hide local condensation conditions. Per-sensor DPU analysis is
    important for identifying spatially localised risk.

5.  **Simplified thermal equations:** The Grey-Box model contains two
    temperature states and does not explicitly represent full airflow,
    moisture transport, fruit respiration or all refrigeration-cycle
    mechanisms.

6.  **Approximate operating states:** Cooling state is inferred from
    event descriptions, rather than obtained from a direct
    compressor-state signal.

7.  **Model generalisation:** Several selected models produce negative
    test (R\^2) values. Performance should be improved and validated
    across additional storage periods.

8.  **Parameter identifiability:** The Grey-Box parameter estimates for
    T2 and T3 include weak-identifiability warnings.

9.  **Spatial uncertainty:** T2 geometry is marked as provisional in the
    notebook and should be verified before detailed spatial conclusions
    are drawn.

10. **Scenario limitations:** What-if simulations are illustrative and
    are not experimentally validated refrigeration-control
    recommendations.

11. **No automatic control:** The system does not issue commands to
    refrigeration, ventilation or defrosting equipment.

------------------------------------------------------------------------

## 16. Future Improvements

The project provides a foundation for a more complete operational
Digital Twin. Potential next steps include:

### 16.1 Live IoT integration

Connect the virtual cold room to live sensor measurements through an
appropriate data-streaming interface, such as MQTT, Kafka or the
original LoRaWAN infrastructure.

### 16.2 Real-time synchronisation

Update sensor locations, thermal states and condensation indicators
automatically as new measurements arrive.

### 16.3 Improved condensation-risk prediction

Develop a model that predicts future humidity and dew point in addition
to air and apple-surface temperature. This would enable future DPU and
condensation-potential forecasting rather than temperature-only
forecasting.

### 16.4 Improved physical modelling

Extend the Grey-Box model to represent airflow, ventilation, humidity
dynamics, moisture transport and relevant refrigeration-cycle effects.

### 16.5 Direct condensation validation

Integrate wetness sensors or another suitable direct surface-moisture
measurement to validate the DPU-based condensation indicator.

### 16.6 Model generalisation

Improve chronological validation, investigate distribution shifts,
compare against simple baselines, and test models on additional
independent storage periods.

### 16.7 Operational decision support

Develop a safe decision-support layer that can recommend monitoring or
operating adjustments. Any automatic control should require additional
physical validation and appropriate safety constraints.

### 16.8 Closed-loop Digital Twin

Integrate the virtual model with the physical refrigeration controller,
subject to validation and permission, to enable controlled feedback
between the physical and virtual systems.

------------------------------------------------------------------------

## 17. Technologies Used

  Technology               Application
  ------------------------ ------------------------------------------------------
  Python                   Main programming language
  Pandas                   Data processing and aggregation
  NumPy                    Numerical calculations
  SciPy                    Physical parameter estimation and matrix exponential
  Scikit-learn             Conventional machine-learning models
  PyTorch                  PINN and Hybrid Grey-Box--PINN
  Matplotlib               Static figures
  Plotly                   Interactive 3D visualisation and dashboards
  python-docx              Reading experimental metadata documents
  Joblib                   Saving conventional machine-learning models
  Jupyter / Google Colab   Notebook execution

------------------------------------------------------------------------

## 18. References and Dataset Citation

### Primary research article

Jedermann, R., Hoffmann, T. G., Neuwald, D. A., Büchele, F., & Mahajan,
P. V. (2026). Dew point undershoot mechanisms driving surface
condensation in commercial apple cold storage. *Postharvest Biology and
Technology, 236*, 114264.

https://doi.org/10.1016/j.postharvbio.2026.114264

### Dataset article

Jedermann, R., Hoffmann, T. G., Neuwald, D. A., Büchele, F., & Mahajan,
P. V. (2026). Time-series dataset of air temperature, fruit surface
temperature and humidity in commercial apple cold storage. *Data in
Brief, 68*, 113157.

https://doi.org/10.1016/j.dib.2026.113157

### Original dataset

Jedermann, R., Hoffmann, T. G., Neuwald, D. A., Büchele, F., & Mahajan,
P. V. (2026). *Air, surface and dew point temperature under high
humidity conditions during commercial cold storage of apples*
\[Dataset\]. Mendeley Data, Version 2.

https://doi.org/10.17632/h4sghvyjyt.2

### Digital Twin background

Jedermann, R., Singh, K., Lang, W., & Mahajan, P. (2023). Digital twin
concepts for linking live sensor data with real-time models. *Journal of
Sensors and Sensor Systems, 12*, 111--121.

https://doi.org/10.5194/jsss-12-111-2023

------------------------------------------------------------------------

## Project Summary

This project demonstrates an offline, physics-informed Digital Twin
prototype for commercial apple cold storage. It combines real historical
sensor data, thermodynamic calculations, spatial reconstruction,
physical thermal modelling, machine learning, physics-informed deep
learning, interactive visualisation and scenario simulation.

The work provides a foundation for developing a more complete real-time
Digital Twin capable of continuous sensor synchronisation, predictive
condensation-risk assessment and refrigeration decision support.

**Current achievement:** Historical-data-driven virtual cold-room
representation with physical and machine-learning forecasting,
interactive 3D visualisation and illustrative thermal scenario
simulations.

**Next development stage:** Live IoT integration, future humidity and
DPU prediction, model validation and safe closed-loop operation.
