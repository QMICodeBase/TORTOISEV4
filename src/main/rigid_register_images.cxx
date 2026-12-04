#ifndef RIGIDREGISTERIMAGES_CXX
#define RIGIDREGISTERIMAGES_CXX

#include "rigid_register_images.h"


#include "itkEuler3DTransform.h"
#include "itkCorrelationImageToImageMetricv4.h"
#include "itkMattesMutualInformationImageToImageMetricv4.h"
#include "itkANTSNeighborhoodCorrelationImageToImageMetricv4.h"
#include "itkCenteredTransformInitializer.h"
#include "itkImageRegistrationMethodv4.h"
#include "itkConjugateGradientLineSearchOptimizerv4.h"
#include "itkImageMomentsCalculator.h"
#include "itkMultiStartOptimizerv4.h"
#include "itkAmoebaOptimizerv4.h"
#include "itkMeanSquaresImageToImageMetricv4.h"
#include "itkPowellOptimizerv4.h"


QuadraticTransformType::Pointer CompositeLinearToQuadratic(const CompositeTransformType * compositeTransform, std::string phase)
{
    typedef   itk::Euler3DTransform<double> RigidTransformType;
    RigidTransformType::Pointer total_rigid= RigidTransformType::New();
    total_rigid->SetIdentity();
    total_rigid->SetComputeZYX(true);

    for( unsigned int n = 0; n < compositeTransform->GetNumberOfTransforms(); n++ )
    {
        RigidTransformType::Pointer curr_trans = dynamic_cast<RigidTransformType* const>( compositeTransform->GetNthTransform( n ).GetPointer() );
        total_rigid->Compose( curr_trans, true );
    }

    QuadraticTransformType::Pointer quad_trans= QuadraticTransformType::New();

    quad_trans->SetPhase(phase);
    quad_trans->SetIdentity();

    QuadraticTransformType::ParametersType params = quad_trans->GetParameters();
    params[0]=total_rigid->GetOffset()[0];
    params[1]=total_rigid->GetOffset()[1];
    params[2]=total_rigid->GetOffset()[2];
    params[3]= total_rigid->GetAngleX();
    params[4]= total_rigid->GetAngleY();
    params[5]= total_rigid->GetAngleZ();

    quad_trans->SetParameters(params);

    return quad_trans;
}

#include "itkTranslationTransform.h"
RigidTransformType::Pointer  TranslationRegisterImages(ImageType3D::Pointer fixed_img, ImageType3D::Pointer moving_img,std::string metric_type,bool onlyXZ)
{
    int NITK= TORTOISE::GetAvailableITKThreadFor();

    typedef itk::MattesMutualInformationImageToImageMetricv4<ImageType3D,ImageType3D> MetricType3;
    MetricType3::Pointer m= MetricType3::New();
    m->SetNumberOfHistogramBins(40);
    m->SetMaximumNumberOfWorkUnits(NITK);

    typedef itk::CorrelationImageToImageMetricv4<ImageType3D,ImageType3D> MetricType2;
    MetricType2::Pointer m2= MetricType2::New();
    m2->SetMaximumNumberOfWorkUnits(NITK);


    using MetricType =itk::ImageToImageMetricv4<ImageType3D,ImageType3D> ;
    MetricType::Pointer         metric        = nullptr;
    if(metric_type=="CC")
        metric=m2;
    else
        metric=m;

    using TranslationTransformType = itk::TranslationTransform<double,3>;
    TranslationTransformType::Pointer initial_transform = TranslationTransformType::New();
    initial_transform->SetIdentity();


    itk::ContinuousIndex<double,3> mid_ind;
    mid_ind[0]= (fixed_img->GetLargestPossibleRegion().GetSize()[0]-1)/2.;
    mid_ind[1]= (fixed_img->GetLargestPossibleRegion().GetSize()[1]-1)/2.;
    mid_ind[2]= (fixed_img->GetLargestPossibleRegion().GetSize()[2]-1)/2.;
    ImageType3D::PointType mid_pt;
    fixed_img->TransformContinuousIndexToPhysicalPoint(mid_ind,mid_pt);

    RigidTransformType::FixedParametersType rot_center;
    rot_center.set_size(3);
    rot_center[0]=mid_pt[0];
    rot_center[1]=mid_pt[1];
    rot_center[2]=mid_pt[2];
    initial_transform->SetFixedParameters(rot_center);


    RigidTransformType::Pointer init_rigid= RigidTransformType::New();
    init_rigid->SetIdentity();
    init_rigid->SetFixedParameters(rot_center);




    typedef itk::CenteredTransformInitializer<RigidTransformType, ImageType3D, ImageType3D> TransformInitializerType;
    typename TransformInitializerType::Pointer initializer = TransformInitializerType::New();
    initializer->SetTransform( init_rigid );
    initializer->SetFixedImage( fixed_img );
    initializer->SetMovingImage( moving_img );
    //initializer->GeometryOn();
    initializer->MomentsOn();
    initializer->InitializeTransform();
    auto p =initial_transform->GetParameters();
    p[0]=init_rigid->GetTranslation()[0];
    p[1]=init_rigid->GetTranslation()[1];
    p[2]=init_rigid->GetTranslation()[2];
    initial_transform->SetParameters(p);



    using RigidRegistrationType = itk::ImageRegistrationMethodv4<ImageType3D, ImageType3D, TranslationTransformType> ;
    RigidRegistrationType::Pointer rigidRegistration = RigidRegistrationType::New();

    rigidRegistration->SetFixedImage( 0, fixed_img );
    rigidRegistration->SetMovingImage( 0, moving_img );
    rigidRegistration->SetMetric( metric );
    rigidRegistration->SetNumberOfWorkUnits(NITK);
    rigidRegistration->GetMultiThreader()->SetMaximumNumberOfThreads(NITK);
    rigidRegistration->GetMultiThreader()->SetNumberOfWorkUnits(NITK);


    RigidRegistrationType::ShrinkFactorsArrayType shrinkFactorsPerLevel;
    shrinkFactorsPerLevel.SetSize( 3 );
    shrinkFactorsPerLevel[0] = 4;
    shrinkFactorsPerLevel[1] = 2;
    shrinkFactorsPerLevel[2] = 1;

    RigidRegistrationType::SmoothingSigmasArrayType smoothingSigmasPerLevel;
    smoothingSigmasPerLevel.SetSize( 3 );
    smoothingSigmasPerLevel[0] = 2.;
    smoothingSigmasPerLevel[1] = 1.;
    smoothingSigmasPerLevel[2] = 0.25;

    std::vector<unsigned int> currentStageIterations;
    currentStageIterations.push_back(10000);
    currentStageIterations.push_back(1000);
    currentStageIterations.push_back(1000);



    rigidRegistration->SetNumberOfLevels( 3 );
    rigidRegistration->SetSmoothingSigmasPerLevel( smoothingSigmasPerLevel );
    rigidRegistration->SetShrinkFactorsPerLevel( shrinkFactorsPerLevel );
    rigidRegistration->SetSmoothingSigmasAreSpecifiedInPhysicalUnits(false);
    rigidRegistration->SetMetricSamplingPercentage(1.);


    rigidRegistration->SetMetricSamplingStrategy(RigidRegistrationType::MetricSamplingStrategyEnum::NONE);
    rigidRegistration->SetInitialTransform(initial_transform);
    rigidRegistration->SetInPlace(true);


    float learningRate = 0.5;
    using ScalesEstimatorType= itk::RegistrationParameterScalesFromPhysicalShift<MetricType>;

    ScalesEstimatorType::Pointer scalesEstimator = ScalesEstimatorType::New();
    scalesEstimator->SetMetric( metric );
    scalesEstimator->SetTransformForward( true );

    //CommandIterationUpdate::Pointer observer = CommandIterationUpdate::New();


    typedef itk::ConjugateGradientLineSearchOptimizerv4Template<double> ConjugateGradientDescentOptimizerType;
    typename ConjugateGradientDescentOptimizerType::Pointer optimizer = ConjugateGradientDescentOptimizerType::New();
    optimizer->SetLowerLimit( 0 );
    optimizer->SetUpperLimit( 4 );
    optimizer->SetEpsilon( 0.15 );
    optimizer->SetLearningRate( learningRate );
    optimizer->SetMaximumStepSizeInPhysicalUnits( learningRate );
    optimizer->SetNumberOfIterations( 1000 );
    optimizer->SetScalesEstimator( scalesEstimator );
    optimizer->SetMinimumConvergenceValue( 1E-5 );
    optimizer->SetConvergenceWindowSize( 10 );
    optimizer->SetDoEstimateLearningRateAtEachIteration( true);
    optimizer->SetDoEstimateLearningRateOnce( false );
    if(onlyXZ)
    {
        ConjugateGradientDescentOptimizerType::ScalesType weights;
        weights.set_size(initial_transform->GetParameters().GetSize());
        weights.fill(1);
        weights[1]=0;
        optimizer->SetWeights(weights);
    }

    rigidRegistration->SetOptimizer(optimizer);


    //optimizer->AddObserver(itk::IterationEvent(), observer );


    try
    {
        rigidRegistration->Update();
    }
    catch( itk::ExceptionObject & e )
    {
        std::cout << "Exception caught: " << e << std::endl;
    }

    RigidTransformType::Pointer final_trans =RigidTransformType::New();
    TranslationTransformType::Pointer tr_trans = const_cast<TranslationTransformType *>(rigidRegistration->GetOutput()->Get() );
    final_trans->SetFixedParameters(rot_center);
    RigidTransformType::TranslationType tr;
    tr[0]=tr_trans->GetParameters()[0];
    tr[1]=tr_trans->GetParameters()[1];
    tr[2]=tr_trans->GetParameters()[2];
    final_trans->SetTranslation(tr);
    return final_trans;

}


RigidPhaseScaleTransformType::Pointer RigidScaleShearRegisterImages(ImageType3D::Pointer fixed_img, ImageType3D::Pointer moving_img,int phase_dim ,std::string metric_type,float lr,RigidTransformType::Pointer in_trans)
{
    int NITK= TORTOISE::GetAvailableITKThreadFor();

    typedef itk::MattesMutualInformationImageToImageMetricv4<ImageType3D,ImageType3D> MetricType3;
    MetricType3::Pointer m= MetricType3::New();
    m->SetNumberOfHistogramBins(40);
    m->SetMaximumNumberOfWorkUnits(NITK);


    typedef itk::CorrelationImageToImageMetricv4<ImageType3D,ImageType3D> MetricType2;
    MetricType2::Pointer m2= MetricType2::New();
    m2->SetMaximumNumberOfWorkUnits(NITK);

    typedef itk::ANTSNeighborhoodCorrelationImageToImageMetricv4<ImageType3D,ImageType3D> MetricType4;
    MetricType4::Pointer m3= MetricType4::New();
    MetricType4::RadiusType rad; rad.Fill(4);
    m3->SetMaximumNumberOfWorkUnits(NITK);
    m3->SetRadius(rad);


    using MetricType =itk::ImageToImageMetricv4<ImageType3D,ImageType3D> ;
    MetricType::Pointer         metric        = nullptr;
    if(metric_type=="CC")
        metric=m2;
    else if(metric_type=="CC2")
        metric=m3;
    else
        metric=m;

    RigidPhaseScaleTransformType::Pointer initial_transform = RigidPhaseScaleTransformType::New();
    initial_transform->SetPhaseAxis(phase_dim);
    initial_transform->SetIdentity();
    initial_transform->SetComputeZYX(true);



    itk::ContinuousIndex<double,3> mid_ind;
    mid_ind[0]= (fixed_img->GetLargestPossibleRegion().GetSize()[0]-1)/2.;
    mid_ind[1]= (fixed_img->GetLargestPossibleRegion().GetSize()[1]-1)/2.;
    mid_ind[2]= (fixed_img->GetLargestPossibleRegion().GetSize()[2]-1)/2.;
    ImageType3D::PointType mid_pt;
    fixed_img->TransformContinuousIndexToPhysicalPoint(mid_ind,mid_pt);

    RigidTransformType::FixedParametersType rot_center;
    rot_center.set_size(3);
    rot_center[0]=mid_pt[0];
    rot_center[1]=mid_pt[1];
    rot_center[2]=mid_pt[2];
    initial_transform->SetFixedParameters(rot_center);


    if(in_trans==nullptr)
    {
        typedef itk::CenteredTransformInitializer<RigidPhaseScaleTransformType, ImageType3D, ImageType3D> TransformInitializerType;
        typename TransformInitializerType::Pointer initializer = TransformInitializerType::New();

        initializer->SetTransform( initial_transform );
        initializer->SetFixedImage( fixed_img );
        initializer->SetMovingImage( moving_img );
        //initializer->GeometryOn();
        initializer->MomentsOn();
        initializer->InitializeTransform();
    }
    else
    {
        auto p = initial_transform->GetParameters();
        p[0]= in_trans->GetParameters()[0];
        p[1]= in_trans->GetParameters()[1];
        p[2]= in_trans->GetParameters()[2];
        p[3]= in_trans->GetParameters()[3];
        p[4]= in_trans->GetParameters()[4];
        p[5]= in_trans->GetParameters()[5];

        if(phase_dim==0)
        {
            p[6]=1;p[7]=0;p[8]=0;
        }
        if(phase_dim==1)
        {
            p[6]=0;p[7]=1;p[8]=0;
        }
        if(phase_dim==2)
        {
            p[6]=0;p[7]=0;p[8]=1;
        }

        initial_transform->SetParameters(p);
    }


    using RigidRegistrationType = itk::ImageRegistrationMethodv4<ImageType3D, ImageType3D, RigidPhaseScaleTransformType> ;
    RigidRegistrationType::Pointer rigidRegistration = RigidRegistrationType::New();

    rigidRegistration->SetFixedImage( 0, fixed_img );
    rigidRegistration->SetMovingImage( 0, moving_img );
    rigidRegistration->SetMetric( metric );
    rigidRegistration->SetNumberOfWorkUnits(NITK);
    rigidRegistration->GetMultiThreader()->SetMaximumNumberOfThreads(NITK);
    rigidRegistration->GetMultiThreader()->SetNumberOfWorkUnits(NITK);


    RigidRegistrationType::ShrinkFactorsArrayType shrinkFactorsPerLevel;
    shrinkFactorsPerLevel.SetSize( 4 );
    shrinkFactorsPerLevel[0] = 6;
    shrinkFactorsPerLevel[1] = 4;
    shrinkFactorsPerLevel[2] = 2;
    shrinkFactorsPerLevel[3] = 1;

    RigidRegistrationType::SmoothingSigmasArrayType smoothingSigmasPerLevel;
    smoothingSigmasPerLevel.SetSize( 4 );
    smoothingSigmasPerLevel[0] = 3;
    smoothingSigmasPerLevel[1] = 2.;
    smoothingSigmasPerLevel[2] = 1.;
    smoothingSigmasPerLevel[3] = 0.25;

    std::vector<unsigned int> currentStageIterations;
    currentStageIterations.push_back(10000);
    currentStageIterations.push_back(1000);
    currentStageIterations.push_back(1000);
    currentStageIterations.push_back(100);



    rigidRegistration->SetNumberOfLevels( 4 );
    rigidRegistration->SetSmoothingSigmasPerLevel( smoothingSigmasPerLevel );
    rigidRegistration->SetShrinkFactorsPerLevel( shrinkFactorsPerLevel );
    rigidRegistration->SetSmoothingSigmasAreSpecifiedInPhysicalUnits(false);
    rigidRegistration->SetMetricSamplingPercentage(1.);


    rigidRegistration->SetMetricSamplingStrategy(RigidRegistrationType::MetricSamplingStrategyEnum::NONE);
    rigidRegistration->SetInitialTransform(initial_transform);
    rigidRegistration->SetInPlace(true);


    float learningRate = lr;
    using ScalesEstimatorType= itk::RegistrationParameterScalesFromPhysicalShift<MetricType>;

    ScalesEstimatorType::Pointer scalesEstimator = ScalesEstimatorType::New();
    scalesEstimator->SetMetric( metric );
    scalesEstimator->SetTransformForward( true );

    //CommandIterationUpdate::Pointer observer = CommandIterationUpdate::New();


    typedef itk::ConjugateGradientLineSearchOptimizerv4Template<double> ConjugateGradientDescentOptimizerType;
    typename ConjugateGradientDescentOptimizerType::Pointer optimizer = ConjugateGradientDescentOptimizerType::New();
    optimizer->SetLowerLimit( 0 );
    optimizer->SetUpperLimit( 4 );
    optimizer->SetEpsilon( 0.15 );
    optimizer->SetLearningRate( learningRate );
    optimizer->SetMaximumStepSizeInPhysicalUnits( learningRate );
    optimizer->SetNumberOfIterations( 1000 );
    optimizer->SetScalesEstimator( scalesEstimator );
    optimizer->SetMinimumConvergenceValue( 1E-5 );
    optimizer->SetConvergenceWindowSize( 10 );
    optimizer->SetDoEstimateLearningRateAtEachIteration( true);
    optimizer->SetDoEstimateLearningRateOnce( false );

    rigidRegistration->SetOptimizer(optimizer);


    //optimizer->AddObserver(itk::IterationEvent(), observer );

    try
    {

        rigidRegistration->Update();
    }
    catch( itk::ExceptionObject & e )
    {
        std::cout << "Exception caught: " << e << std::endl;

    }

    RigidPhaseScaleTransformType::Pointer final_trans = const_cast<RigidPhaseScaleTransformType *>(rigidRegistration->GetOutput()->Get() );
    return final_trans;
}


RigidTransformType::Pointer RigidRegisterImagesEuler(ImageType3D::Pointer fixed_img, ImageType3D::Pointer moving_img,std::string metric_type,float lr,bool gd, RigidTransformType::Pointer in_trans,bool disable_MI_multithreading)
{
    int NITK= TORTOISE::GetAvailableITKThreadFor();

    typedef itk::MattesMutualInformationImageToImageMetricv4<ImageType3D,ImageType3D> MetricType3;
    MetricType3::Pointer m= MetricType3::New();
    m->SetNumberOfHistogramBins(40);    
    if(disable_MI_multithreading)
        m->SetMaximumNumberOfWorkUnits(1);
    else
        m->SetMaximumNumberOfWorkUnits(NITK);
    m->SetFixedImage(fixed_img);
    m->SetMovingImage(moving_img);

    MetricType3::Pointer m4= MetricType3::New();
    m4->SetNumberOfHistogramBins(100);
    if(disable_MI_multithreading)
        m4->SetMaximumNumberOfWorkUnits(1);
    else
        m4->SetMaximumNumberOfWorkUnits(NITK);

    m4->SetFixedImage(fixed_img);
    m4->SetMovingImage(moving_img);

    typedef itk::CorrelationImageToImageMetricv4<ImageType3D,ImageType3D> MetricType2;
    MetricType2::Pointer m2= MetricType2::New();
    m2->SetMaximumNumberOfWorkUnits(NITK);
    m2->SetFixedImage(fixed_img);
    m2->SetMovingImage(moving_img);

    typedef itk::ANTSNeighborhoodCorrelationImageToImageMetricv4<ImageType3D,ImageType3D> MetricType5;
    MetricType5::Pointer m5= MetricType5::New();
    m5->SetMaximumNumberOfWorkUnits(NITK);
    m5->SetFixedImage(fixed_img);
    m5->SetMovingImage(moving_img);
    itk::Size<3> rad; rad.Fill(3);
    m5->SetRadius(rad);

    typedef itk::MeanSquaresImageToImageMetricv4<ImageType3D,ImageType3D> MetricType6;
    MetricType6::Pointer m6= MetricType6::New();
    m6->SetMaximumNumberOfWorkUnits(NITK);
    m6->SetFixedImage(fixed_img);
    m6->SetMovingImage(moving_img);


    using MultiMetricType = itk::ObjectToObjectMultiMetricv4<3, 3,ImageType3D>;
    auto multiMetric = MultiMetricType::New();

    // Add metrics with respective weights (e.g., balance intensity and mutual information)
    multiMetric->SetVirtualDomainFromImage(fixed_img);
    multiMetric->AddMetric(m);
    multiMetric->AddMetric(m4);
    multiMetric->AddMetric(m2);
 //   multiMetric->AddMetric(m5);

    using MetricType =itk::ImageToImageMetricv4<ImageType3D,ImageType3D> ;
    MetricType::Pointer         metric        = nullptr;
    if(metric_type=="CC")
        metric=m2;
    else if(metric_type=="MSD")
        metric=m6;
    else
        metric=m;




    RigidTransformType::Pointer initial_transform = RigidTransformType::New();
    initial_transform->SetIdentity();
    initial_transform->SetComputeZYX(true);


    itk::ContinuousIndex<double,3> mid_ind;
    mid_ind[0]= (fixed_img->GetLargestPossibleRegion().GetSize()[0]-1)/2.;
    mid_ind[1]= (fixed_img->GetLargestPossibleRegion().GetSize()[1]-1)/2.;
    mid_ind[2]= (fixed_img->GetLargestPossibleRegion().GetSize()[2]-1)/2.;
    ImageType3D::PointType mid_pt;
    fixed_img->TransformContinuousIndexToPhysicalPoint(mid_ind,mid_pt);



    if(in_trans==nullptr)
    {
        typedef itk::CenteredTransformInitializer<RigidTransformType, ImageType3D, ImageType3D> TransformInitializerType;
        typename TransformInitializerType::Pointer initializer = TransformInitializerType::New();

        initializer->SetTransform( initial_transform );
        initializer->SetFixedImage( fixed_img );
        initializer->SetMovingImage( moving_img );
       // initializer->GeometryOn();
        initializer->MomentsOn();
        initializer->InitializeTransform();
    }
    else
    {
        initial_transform->SetParameters(in_trans->GetParameters());
    }

    RigidTransformType::FixedParametersType rot_center;
    rot_center.set_size(3);
    rot_center[0]=mid_pt[0];
    rot_center[1]=mid_pt[1];
    rot_center[2]=mid_pt[2];
    initial_transform->SetFixedParameters(rot_center);


    using RigidRegistrationType = itk::ImageRegistrationMethodv4<ImageType3D, ImageType3D, RigidTransformType> ;
    RigidRegistrationType::Pointer rigidRegistration = RigidRegistrationType::New();

    rigidRegistration->SetFixedImage( 0, fixed_img );
    rigidRegistration->SetMovingImage( 0, moving_img );
    if(metric_type!="multi")
        rigidRegistration->SetMetric( metric );
    else
    {
        rigidRegistration->SetMetric( multiMetric );
        rigidRegistration->SetFixedImage( 1, fixed_img );
        rigidRegistration->SetMovingImage( 1, moving_img );
        rigidRegistration->SetFixedImage( 2, fixed_img );
        rigidRegistration->SetMovingImage(2, moving_img );
   //     rigidRegistration->SetFixedImage( 3, fixed_img );
     //   rigidRegistration->SetMovingImage(3, moving_img );
    }

    if(disable_MI_multithreading)
    {
        rigidRegistration->SetNumberOfWorkUnits(1);
        rigidRegistration->GetMultiThreader()->SetMaximumNumberOfThreads(1);
        rigidRegistration->GetMultiThreader()->SetNumberOfWorkUnits(1);
    }
    else
    {
        rigidRegistration->SetNumberOfWorkUnits(NITK);
        rigidRegistration->GetMultiThreader()->SetMaximumNumberOfThreads(NITK);
        rigidRegistration->GetMultiThreader()->SetNumberOfWorkUnits(NITK);
    }


    RigidRegistrationType::ShrinkFactorsArrayType shrinkFactorsPerLevel;
    shrinkFactorsPerLevel.SetSize( 4 );
    shrinkFactorsPerLevel[0] = 6;
    shrinkFactorsPerLevel[1] = 4;
    shrinkFactorsPerLevel[2] = 2;
    shrinkFactorsPerLevel[3] = 1;

    RigidRegistrationType::SmoothingSigmasArrayType smoothingSigmasPerLevel;
    smoothingSigmasPerLevel.SetSize( 4 );
    smoothingSigmasPerLevel[0] = 3;
    smoothingSigmasPerLevel[1] = 2.;
    smoothingSigmasPerLevel[2] = 1.;
    smoothingSigmasPerLevel[3] = 0.25;

    std::vector<unsigned int> currentStageIterations;
    currentStageIterations.push_back(10000);
    currentStageIterations.push_back(1000);
    currentStageIterations.push_back(1000);
    currentStageIterations.push_back(100);



    rigidRegistration->SetNumberOfLevels( 4 );
    rigidRegistration->SetSmoothingSigmasPerLevel( smoothingSigmasPerLevel );
    rigidRegistration->SetShrinkFactorsPerLevel( shrinkFactorsPerLevel );
    rigidRegistration->SetSmoothingSigmasAreSpecifiedInPhysicalUnits(false);
    rigidRegistration->SetMetricSamplingPercentage(1.);


    rigidRegistration->SetMetricSamplingStrategy(RigidRegistrationType::MetricSamplingStrategyEnum::NONE);
    rigidRegistration->SetInitialTransform(initial_transform);
    rigidRegistration->SetInPlace(true);


    float learningRate = lr;
    using ScalesEstimatorType= itk::RegistrationParameterScalesFromPhysicalShift<MetricType>;

    ScalesEstimatorType::Pointer scalesEstimator = ScalesEstimatorType::New();
    scalesEstimator->SetMetric( metric );
    scalesEstimator->SetTransformForward( true );

    //CommandIterationUpdate::Pointer observer = CommandIterationUpdate::New();

    if(!gd)
    {
        typedef itk::ConjugateGradientLineSearchOptimizerv4Template<double> ConjugateGradientDescentOptimizerType;
        typename ConjugateGradientDescentOptimizerType::Pointer optimizer = ConjugateGradientDescentOptimizerType::New();
        optimizer->SetLowerLimit( 0 );
        optimizer->SetUpperLimit( 4 );
        optimizer->SetEpsilon( 0.15 );
        optimizer->SetLearningRate( learningRate );
        optimizer->SetMaximumStepSizeInPhysicalUnits( learningRate );
        optimizer->SetNumberOfIterations( 1000 );
        optimizer->SetScalesEstimator( scalesEstimator );
        optimizer->SetMinimumConvergenceValue( 1E-5 );
        optimizer->SetConvergenceWindowSize( 10 );
        optimizer->SetDoEstimateLearningRateAtEachIteration( true);
        optimizer->SetDoEstimateLearningRateOnce( false );

        rigidRegistration->SetOptimizer(optimizer);
    }
    else
    {
        std::cout<<"Doing powell optimizer instead of conjugate..."<<std::endl;

        using OptimizerType= itk::PowellOptimizerv4<double>;
        OptimizerType::Pointer optimizer = OptimizerType::New();
        optimizer->SetStepLength(learningRate);
        optimizer->SetMaximumIteration(1000);
        optimizer->SetStepTolerance(0.001);
        optimizer->SetValueTolerance(0.0001);



        /*
        //typedef itk::AmoebaOptimizerv4 OptimizerType;
        typedef itk::GradientDescentOptimizerv4 OptimizerType;
        OptimizerType::Pointer optimizer = OptimizerType::New();
        optimizer->SetLearningRate( learningRate );
        optimizer->SetMaximumStepSizeInPhysicalUnits( learningRate );
        optimizer->SetNumberOfIterations( 1000 );
        optimizer->SetScalesEstimator( scalesEstimator );
        optimizer->SetMinimumConvergenceValue( 1E-5 );
        optimizer->SetConvergenceWindowSize( 10 );
        optimizer->SetDoEstimateLearningRateAtEachIteration( false);
*/

        rigidRegistration->SetOptimizer(optimizer);

    }

    //optimizer->AddObserver(itk::IterationEvent(), observer );

    try
    {

        rigidRegistration->Update();
    }
    catch( itk::ExceptionObject & e )
    {
        std::cout << "Exception caught: " << e << std::endl;

    }

    RigidTransformType::Pointer final_trans = const_cast<RigidTransformType *>(rigidRegistration->GetOutput()->Get() );
    return final_trans;
}




RigidTransformType::Pointer RigidRegisterImagesEulerSmall(ImageType3D::Pointer fixed_img, ImageType3D::Pointer moving_img,std::string metric_type)
{
    int NITK= TORTOISE::GetAvailableITKThreadFor();

    typedef itk::MattesMutualInformationImageToImageMetricv4<ImageType3D,ImageType3D> MetricType3;
    MetricType3::Pointer m= MetricType3::New();
    m->SetNumberOfHistogramBins(40);
    m->SetMaximumNumberOfWorkUnits(NITK);


    typedef itk::CorrelationImageToImageMetricv4<ImageType3D,ImageType3D> MetricType2;
    MetricType2::Pointer m2= MetricType2::New();
    m2->SetMaximumNumberOfWorkUnits(NITK);

    typedef itk::ANTSNeighborhoodCorrelationImageToImageMetricv4<ImageType3D,ImageType3D> MetricType4;
    MetricType4::Pointer m3= MetricType4::New();
    MetricType4::RadiusType rad; rad.Fill(4);
    m3->SetMaximumNumberOfWorkUnits(NITK);
    m3->SetRadius(rad);



    using MetricType =itk::ImageToImageMetricv4<ImageType3D,ImageType3D> ;
    MetricType::Pointer         metric        = nullptr;
    if(metric_type=="CC")
        metric=m2;
    else if(metric_type=="CC2")
        metric=m3;
    else
        metric=m;

    RigidTransformType::Pointer initial_transform = RigidTransformType::New();
    initial_transform->SetIdentity();
    initial_transform->SetComputeZYX(true);


    itk::ContinuousIndex<double,3> mid_ind;
    mid_ind[0]= (fixed_img->GetLargestPossibleRegion().GetSize()[0]-1)/2.;
    mid_ind[1]= (fixed_img->GetLargestPossibleRegion().GetSize()[1]-1)/2.;
    mid_ind[2]= (fixed_img->GetLargestPossibleRegion().GetSize()[2]-1)/2.;
    ImageType3D::PointType mid_pt;
    fixed_img->TransformContinuousIndexToPhysicalPoint(mid_ind,mid_pt);

    RigidTransformType::FixedParametersType rot_center;
    rot_center.set_size(3);
    rot_center[0]=mid_pt[0];
    rot_center[1]=mid_pt[1];
    rot_center[2]=mid_pt[2];
    initial_transform->SetFixedParameters(rot_center);

    typedef itk::CenteredTransformInitializer<RigidTransformType, ImageType3D, ImageType3D> TransformInitializerType;
    typename TransformInitializerType::Pointer initializer = TransformInitializerType::New();

    initializer->SetTransform( initial_transform );
    initializer->SetFixedImage( fixed_img );
    initializer->SetMovingImage( moving_img );
    //initializer->GeometryOn();
    initializer->MomentsOn();
    initializer->InitializeTransform();




    using RigidRegistrationType = itk::ImageRegistrationMethodv4<ImageType3D, ImageType3D, RigidTransformType> ;
    RigidRegistrationType::Pointer rigidRegistration = RigidRegistrationType::New();

    rigidRegistration->SetFixedImage( 0, fixed_img );
    rigidRegistration->SetMovingImage( 0, moving_img );
    rigidRegistration->SetMetric( metric );
    rigidRegistration->SetNumberOfWorkUnits(NITK);
    rigidRegistration->GetMultiThreader()->SetMaximumNumberOfThreads(NITK);
    rigidRegistration->GetMultiThreader()->SetNumberOfWorkUnits(NITK);


    RigidRegistrationType::ShrinkFactorsArrayType shrinkFactorsPerLevel;
    shrinkFactorsPerLevel.SetSize( 2 );
    shrinkFactorsPerLevel[0] = 4;
    shrinkFactorsPerLevel[1] = 2;

    RigidRegistrationType::SmoothingSigmasArrayType smoothingSigmasPerLevel;
    smoothingSigmasPerLevel.SetSize( 2 );
    smoothingSigmasPerLevel[0] = 2.5;
    smoothingSigmasPerLevel[1] = 1.5;

    std::vector<unsigned int> currentStageIterations;
    currentStageIterations.push_back(20);
    currentStageIterations.push_back(10);


    rigidRegistration->SetNumberOfLevels( 2 );
    rigidRegistration->SetSmoothingSigmasPerLevel( smoothingSigmasPerLevel );
    rigidRegistration->SetShrinkFactorsPerLevel( shrinkFactorsPerLevel );
    rigidRegistration->SetSmoothingSigmasAreSpecifiedInPhysicalUnits(false);
    rigidRegistration->SetMetricSamplingPercentage(1.);


    rigidRegistration->SetMetricSamplingStrategy(RigidRegistrationType::MetricSamplingStrategyEnum::NONE);
    rigidRegistration->SetInitialTransform(initial_transform);
    rigidRegistration->SetInPlace(true);

    //  std::cout<< initial_transform->GetParameters()<<std::endl;


    float learningRate = 0.01;
    using ScalesEstimatorType= itk::RegistrationParameterScalesFromPhysicalShift<MetricType>;

    ScalesEstimatorType::Pointer scalesEstimator = ScalesEstimatorType::New();
    scalesEstimator->SetMetric( metric );
    scalesEstimator->SetTransformForward( true );

    //CommandIterationUpdate::Pointer observer = CommandIterationUpdate::New();


    typedef itk::GradientDescentOptimizerv4 OptimizerType;
    OptimizerType::Pointer optimizer = OptimizerType::New();

    //typedef itk::ConjugateGradientLineSearchOptimizerv4Template<double> ConjugateGradientDescentOptimizerType;
    //typename ConjugateGradientDescentOptimizerType::Pointer optimizer = ConjugateGradientDescentOptimizerType::New();
    //optimizer->SetLowerLimit( 0 );
    //optimizer->SetUpperLimit( 4 );
    //optimizer->SetEpsilon( 0.15 );
    optimizer->SetLearningRate( learningRate );
    optimizer->SetMaximumStepSizeInPhysicalUnits( learningRate );
    //optimizer->SetNumberOfIterations( 1000 );
    optimizer->SetScalesEstimator( scalesEstimator );
    optimizer->SetMinimumConvergenceValue( 1E-5 );
    optimizer->SetConvergenceWindowSize( 10 );
    //optimizer->SetDoEstimateLearningRateAtEachIteration( true);
    //optimizer->SetDoEstimateLearningRateOnce( false );
    //optimizer->AddObserver(itk::IterationEvent(), observer );

    rigidRegistration->SetOptimizer(optimizer);

    try
    {

        rigidRegistration->Update();
    }
    catch( itk::ExceptionObject & e )
    {
        std::cout << "Exception caught: " << e << std::endl;

    }

    RigidTransformType::Pointer final_trans = const_cast<RigidTransformType *>(rigidRegistration->GetOutput()->Get() );
    return final_trans;


}




QuadraticTransformType::Pointer RigidRegisterImages(ImageType3D::Pointer fixed_img, ImageType3D::Pointer moving_img,std::string metric_type)
{

    RigidTransformType::Pointer final_trans= RigidRegisterImagesEuler(fixed_img,  moving_img, metric_type);

    CompositeTransformType::Pointer initial_rigids= CompositeTransformType::New();
    initial_rigids->AddTransform( final_trans );

    QuadraticTransformType::Pointer final_quad= CompositeLinearToQuadratic(initial_rigids,"vertical");

    return final_quad;
}


RigidTransformType::Pointer MultiStartRigidSearch(ImageType3D::Pointer fixed_img, ImageType3D::Pointer moving_img,std::string metric_type)
{
    typedef double RealType;
    typedef float  PixelType;

    /** Define All Parameters Here */
    double       pi = vnl_math::pi;                // probably a vnl alternative
    RealType     searchfactor = 22.5;                // in degrees, passed by user
    unsigned int mibins = 40;                      // for mattes MI metric
    RealType     degtorad = 0.0174532925;          // to convert degrees to radians
    RealType     localoptimizerlearningrate = 0.1; // for local search via conjgrad
    unsigned int localoptimizeriterations = 20;    // for local search via conjgrad
        // piover4 is (+/-) for cross-section of the sphere to multi-start search in increments
        // of searchfactor ( converted from degrees to radians ).
        // the search is centered +/- from the principal axis alignment of the images.
    RealType piover4 = pi / 4; // works in preliminary practical examples in 3D, in 2D use pi.

    typedef itk::ImageMomentsCalculator<ImageType3D>                 ImageCalculatorType;
    typedef itk::Vector<float, 3>                              VectorType;
    typedef itk::MultiStartOptimizerv4         OptimizerType;
    typedef  OptimizerType::ScalesType ScalesType;
    //typedef itk::MattesMutualInformationImageToImageMetricv4<ImageType3D, ImageType3D, ImageType3D> MetricType;


    typedef itk::MattesMutualInformationImageToImageMetricv4<ImageType3D,ImageType3D> MetricType3;
    typedef itk::CorrelationImageToImageMetricv4<ImageType3D,ImageType3D> MetricType2;
    using MetricType =itk::ImageToImageMetricv4<ImageType3D,ImageType3D> ;

    typedef itk::RegistrationParameterScalesFromPhysicalShift<MetricType>        RegistrationParameterScalesFromPhysicalShiftType;
    typedef  itk::ConjugateGradientLineSearchOptimizerv4 LocalOptimizerType;





    VectorType ccg1,ccg2;


    searchfactor *= degtorad; // convert degrees to radians
    ImageType3D::Pointer image1 = fixed_img;
    ImageType3D::Pointer image2 = moving_img;

    ImageCalculatorType::Pointer calculator1 = ImageCalculatorType::New();
    ImageCalculatorType::Pointer calculator2 = ImageCalculatorType::New();
    calculator1->SetImage(  image1 );
    calculator2->SetImage(  image2 );
    ImageCalculatorType::VectorType fixed_center;
    fixed_center.Fill(0);
    ImageCalculatorType::VectorType moving_center;
    moving_center.Fill(0);
    try
    {
        calculator1->Compute();
        fixed_center = calculator1->GetCenterOfGravity();
        ccg1 = calculator1->GetCenterOfGravity();
        try
        {
            calculator2->Compute();
            moving_center = calculator2->GetCenterOfGravity();
            ccg2 = calculator2->GetCenterOfGravity();
        }
        catch( ... )
        {
            std::cerr << " zero image2 error ";
            fixed_center.Fill(0);
        }
    }
    catch( ... )
    {
        std::cerr << " zero image1 error ";
    }


    RigidTransformType::Pointer affine1 = RigidTransformType::New(); // translation to center
    RigidTransformType::OffsetType trans = affine1->GetOffset();
    itk::Point<double, 3> trans2;
    for( unsigned int i = 0; i < 3; i++ )
    {
        trans[i] = moving_center[i] - fixed_center[i];
        trans2[i] =  fixed_center[i] * ( 1 );
    }
    affine1->SetIdentity();
    affine1->SetOffset( trans );
    affine1->SetCenter( trans2 );




    RigidTransformType::Pointer affinesearch = RigidTransformType::New();
    affinesearch->SetIdentity();
    affinesearch->SetCenter( trans2 );


    OptimizerType::Pointer  mstartOptimizer = OptimizerType::New();
    MetricType::ParametersType newparams(  affine1->GetParameters() );



/*

    MetricType3::Pointer m= MetricType3::New();
    m->SetNumberOfHistogramBins(mibins);

    MetricType2::Pointer m2= MetricType2::New();


    MetricType::Pointer         mimetric        = nullptr;
    if(metric_type=="CC")
        mimetric=m2;
    else
        mimetric=m;
*/

    typedef itk::MattesMutualInformationImageToImageMetricv4<ImageType3D,ImageType3D> MetricType3;
    MetricType3::Pointer m= MetricType3::New();
    m->SetNumberOfHistogramBins(40);
    m->SetFixedImage(fixed_img);
    m->SetMovingImage(moving_img);

    MetricType3::Pointer m4= MetricType3::New();
    m4->SetNumberOfHistogramBins(100);
    m4->SetFixedImage(fixed_img);
    m4->SetMovingImage(moving_img);

    typedef itk::CorrelationImageToImageMetricv4<ImageType3D,ImageType3D> MetricType2;
    MetricType2::Pointer m2= MetricType2::New();
    m2->SetFixedImage(fixed_img);
    m2->SetMovingImage(moving_img);


    using MultiMetricType = itk::ObjectToObjectMultiMetricv4<3, 3,ImageType3D>;
    auto multiMetric = MultiMetricType::New();

    // Add metrics with respective weights (e.g., balance intensity and mutual information)
    multiMetric->SetVirtualDomainFromImage(fixed_img);
    multiMetric->AddMetric(m);
    multiMetric->AddMetric(m4);
    multiMetric->AddMetric(m2);
    multiMetric->SetMovingTransform(affinesearch);
    multiMetric->Initialize();




    RegistrationParameterScalesFromPhysicalShiftType::Pointer shiftScaleEstimator =      RegistrationParameterScalesFromPhysicalShiftType::New();
    shiftScaleEstimator->SetMetric( m2 );
    shiftScaleEstimator->SetTransformForward( true ); // by default, scales for the moving transform
    RegistrationParameterScalesFromPhysicalShiftType::ScalesType         movingScales( affinesearch->GetNumberOfParameters() );
    shiftScaleEstimator->EstimateScales( movingScales );
    mstartOptimizer->SetScales( movingScales );
    mstartOptimizer->SetMetric( multiMetric );
    OptimizerType::ParametersListType parametersList = mstartOptimizer->GetParametersList();

    affinesearch->SetComputeZYX(true);
    affinesearch->SetIdentity();
    affinesearch->SetCenter( trans2 );
    affinesearch->SetOffset( trans );
    parametersList.push_back( affinesearch->GetParameters() );
    for( double ang1 = ( piover4 * (-1) ); ang1 <= ( piover4 + searchfactor ); ang1 = ang1 + searchfactor )
    {
        for( double ang2 = ( piover4 * (-1) ); ang2 <= ( piover4 + searchfactor ); ang2 = ang2 + searchfactor )
        {
            for( double ang3 = ( piover4 * (-1) ); ang3 <= ( piover4 + searchfactor ); ang3 = ang3 + searchfactor )
            {
                affinesearch->SetIdentity();
                affinesearch->SetCenter( trans2 );
                affinesearch->SetOffset( trans );
                affinesearch->SetRotation(ang1,ang2,ang3);
                parametersList.push_back( affinesearch->GetParameters() );
            }
        }
    }
    mstartOptimizer->SetParametersList( parametersList );


    LocalOptimizerType::Pointer  localoptimizer = LocalOptimizerType::New();
    //localoptimizer->SetMetric( mimetric );
    localoptimizer->SetMetric( multiMetric );
    localoptimizer->SetScales( movingScales );
    localoptimizer->SetLearningRate( localoptimizerlearningrate );
    localoptimizer->SetMaximumStepSizeInPhysicalUnits( localoptimizerlearningrate ); // * sqrt( small_step )
    localoptimizer->SetNumberOfIterations( localoptimizeriterations );
    localoptimizer->SetLowerLimit( 0 );
    localoptimizer->SetUpperLimit( 2 );
    localoptimizer->SetEpsilon( 0.1 );
    localoptimizer->SetMaximumLineSearchIterations( 20 );
    localoptimizer->SetDoEstimateLearningRateOnce( true );
    localoptimizer->SetMinimumConvergenceValue( 1.e-6 );
    localoptimizer->SetConvergenceWindowSize( 3 );
    if( localoptimizeriterations > 0 )
    {
        mstartOptimizer->SetLocalOptimizer( localoptimizer );
    }
    mstartOptimizer->StartOptimization();

    RigidTransformType::Pointer bestaffine = RigidTransformType::New();
    bestaffine->SetCenter( trans2 );
    bestaffine->SetParameters( mstartOptimizer->GetBestParameters() );

    return bestaffine;

}




#endif
